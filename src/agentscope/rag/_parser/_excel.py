# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Excel (.xlsx / .xlsm / .xls) file parser.

Reads an Excel workbook sheet-by-sheet and emits :class:`Section`
objects.  Each sheet's tabular content is rendered as a single text
section (in Markdown or JSON format); embedded images (when enabled)
are emitted as their own :class:`DataBlock` sections.

Supported options: ``include_sheet_names``, ``include_cell_coordinates``,
Supported options: ``include_sheet_names``, ``include_cell_coordinates``,
``include_image``, ``separate_sheet``, ``table_format``,
``visible_sheets_only``, ``visible_cells_only`` and
``fill_merged_cells``.  Chunking is **not** done here — long text stays
intact inside a section and is split downstream by a
:class:`~agentscope.rag.ChunkerBase`.
"""
import base64
import io
import json
from collections.abc import Iterator
from typing import Any, Literal
from zipfile import is_zipfile

from ..._logging import logger
from ...message import Base64Source, DataBlock, TextBlock
from .._document import Section
from ._base import ParserBase
from ._utils import _format_markdown_table_cell, _guess_image_media_type

EXCEL_MEDIA_TYPES = {
    ".xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    ),
    ".xls": "application/vnd.ms-excel",
    ".xlsm": "application/vnd.ms-excel.sheet.macroenabled.12",
}


def _get_excel_column_name(col_index: int) -> str:
    """Convert a 0-based column index to an Excel column name.

    Args:
        col_index (`int`):
            Zero-based column index (0 → ``"A"``, 25 → ``"Z"``,
            26 → ``"AA"``, etc.).

    Returns:
        `str`:
            The corresponding Excel column letter(s).

    Raises:
        `ValueError`:
            If ``col_index`` is negative.
    """
    if col_index < 0:
        raise ValueError(
            f"Column index must be non-negative, got {col_index}.",
        )
    result = ""
    col_index += 1
    while col_index > 0:
        col_index -= 1
        result = chr(ord("A") + col_index % 26) + result
        col_index //= 26
    return result


def _extract_table_data(df: Any) -> list[list[str]]:
    """Extract table data from a DataFrame read with ``header=None``.

    NaN values are converted to empty strings, and Windows-style line
    breaks (``\\r\\n``) are normalised to ``\\n``.

    Args:
        df (`pandas.DataFrame`):
            The DataFrame to extract data from.

    Returns:
        `list[list[str]]`:
            A 2-D list where the first row is the column header and
            subsequent rows contain the cell values as strings.
    """
    import pandas as pd

    rows: list[list[str]] = []
    for _, row in df.iterrows():
        cells: list[str] = []
        for val in row:
            if pd.isna(val):
                cells.append("")
            else:
                text = str(val)
                text = text.replace("\r\n", "\n").replace("\r", "\n")
                cells.append(text)
        rows.append(cells)
    return rows


def _restore_xls_values(df: Any, sheet: Any) -> None:
    """Recover ambiguous pandas values using the original BIFF cell types."""
    from xlrd import XL_CELL_BOOLEAN, XL_CELL_ERROR, XL_CELL_NUMBER
    from xlrd.biffh import error_text_from_code
    import pandas as pd

    # xlrd supports random access. Only look up cells that pandas could
    # have converted to missing values or conflated with a boolean.
    candidates = (df.isna() | df.isin([0, 1])).to_numpy()
    parsed = df.to_numpy(dtype=object, copy=False)
    for row, mask in enumerate(candidates[: sheet.nrows]):
        for col in mask[: sheet.row_len(row)].nonzero()[0]:
            cell = sheet.cell(row, col)
            value = parsed[row, col]
            is_bool = pd.api.types.is_bool(value)
            if cell.ctype == XL_CELL_ERROR and pd.isna(value):
                text = error_text_from_code.get(cell.value)
                if text is not None:
                    df.iat[row, col] = text
            elif cell.ctype == XL_CELL_BOOLEAN and not is_bool:
                df.iat[row, col] = bool(cell.value)
            elif cell.ctype == XL_CELL_NUMBER and is_bool:
                df.iat[row, col] = int(cell.value)


def _restore_native_excel_values(
    df: Any,
    excel_file: Any,
    sheet_name: str,
) -> None:
    """Restore native Excel errors and boolean/numeric cell identities.

    The openpyxl and xlrd readers map native error cells (``#DIV/0!``,
    ``#N/A``, and the other stored error values) to NaN before
    ``dtype=object`` and ``keep_default_na=False`` can preserve them.
    Error values are copied back only into missing cells. Older pandas
    versions also intern equal object values, conflating True/1 and
    False/0 even with dtype=object. Restore boolean and numeric values
    from the workbook pandas already opened, retaining its integer
    normalization. Blanks, text and dates stay as pandas read them.
    Formulas are not evaluated.

    Args:
        df (`pandas.DataFrame`):
            Sheet data read with ``header=None``.
        excel_file (`pandas.ExcelFile`):
            The open Excel file whose ``book`` holds the worksheet.
        sheet_name (`str`):
            Name of the sheet ``df`` was read from.
    """
    import pandas as pd

    if df.empty:
        return

    book = getattr(excel_file, "book", None)
    if book is None:
        return
    if getattr(excel_file, "engine", None) == "xlrd":
        _restore_xls_values(df, book.sheet_by_name(sheet_name))
        return
    sheetnames = getattr(book, "sheetnames", None)
    if sheetnames is None or sheet_name not in sheetnames:
        return

    # A boolean may already appear as 0 or 1 when a number came first.
    if not df.isna().any(axis=None) and not df.isin([0, 1]).any(axis=None):
        return

    worksheet = book[sheet_name]
    if not hasattr(worksheet, "iter_rows"):
        return

    # Local import: openpyxl is an optional RAG dependency.
    from openpyxl.cell.cell import TYPE_BOOL, TYPE_ERROR, TYPE_NUMERIC

    parsed_values = df.to_numpy(dtype=object, copy=False)
    n_rows, n_cols = parsed_values.shape
    for row in worksheet.iter_rows():
        for cell in row:
            data_type = getattr(cell, "data_type", None)
            value = getattr(cell, "value", None)
            if data_type in (TYPE_BOOL, TYPE_NUMERIC):
                if value not in (0, 1):
                    continue
            elif data_type != TYPE_ERROR or not isinstance(value, str):
                continue
            row_idx = getattr(cell, "row", 0) - 1
            col_idx = getattr(cell, "column", 0) - 1
            if (
                row_idx < 0
                or col_idx < 0
                or row_idx >= n_rows
                or col_idx >= n_cols
            ):
                continue
            parsed = parsed_values[row_idx, col_idx]
            if data_type == TYPE_ERROR:
                if pd.isna(parsed):
                    df.iat[row_idx, col_idx] = value
            elif pd.api.types.is_bool(parsed) != (data_type == TYPE_BOOL):
                df.iat[row_idx, col_idx] = (
                    value if data_type == TYPE_BOOL else int(value)
                )


def _read_sheet_images(worksheet: Any) -> list[Any]:
    """Load drawings for one sheet of pandas' read-only workbook."""
    from openpyxl.drawing.spreadsheet_drawing import SpreadsheetDrawing
    from openpyxl.packaging.relationship import get_dependents, get_rels_path
    from openpyxl.reader.drawings import find_images

    archive = worksheet.parent._archive
    path = get_rels_path(worksheet._worksheet_path)
    if path not in archive.namelist():
        return []

    relationships = get_dependents(archive, path)
    images = []
    for rel in relationships.find(SpreadsheetDrawing._rel_type):
        _, drawing_images = find_images(archive, rel.target)
        images.extend(drawing_images)
    return images


def _extract_images_from_worksheet(
    worksheet: Any,
    filename: str,
) -> list[tuple[int, DataBlock]]:
    """Extract images from an openpyxl worksheet with their row positions.

    Args:
        worksheet (`openpyxl.worksheet.worksheet.Worksheet`):
            The openpyxl worksheet to scan for embedded images.
        filename (`str`):
            Source filename, stored in each :class:`DataBlock`'s
            ``name`` field.

    Returns:
        `list[tuple[int, DataBlock]]`:
            A list of ``(row_index, DataBlock)`` tuples, where
            ``row_index`` is 0-based.  Images whose anchor cannot
            be determined default to row 0.
    """
    images: list[tuple[int, DataBlock]] = []

    sheet_images = (
        _read_sheet_images(worksheet)
        if worksheet.parent.read_only
        else worksheet._images
    )
    for img in sheet_images:
        try:
            row_index = 0
            if hasattr(img, "anchor") and hasattr(img.anchor, "_from"):
                row_index = img.anchor._from.row

            img_data = img._data()
            media_type = _guess_image_media_type(img_data)
            b64_data = base64.b64encode(img_data).decode("utf-8")

            images.append(
                (
                    row_index,
                    DataBlock(
                        source=Base64Source(
                            media_type=media_type,
                            data=b64_data,
                        ),
                        name=filename,
                    ),
                ),
            )
        except Exception as e:
            logger.warning("Failed to extract image from worksheet: %s", e)

    return images


def _sheet_is_visible(excel_file: Any, sheet_name: str) -> bool:
    """Return whether a worksheet is visible in the workbook.

    Both Excel engines that pandas may use are supported: openpyxl
    exposes ``sheet_state`` (``"visible"``, ``"hidden"`` or
    ``"veryHidden"``) on ``.xlsx`` worksheets, and xlrd exposes a
    numeric ``visibility`` (``0`` means visible) on ``.xls`` sheets.

    Args:
        excel_file (`pandas.ExcelFile`):
            The open Excel file whose ``book`` holds the worksheets.
        sheet_name (`str`):
            Name of the worksheet to inspect.

    Returns:
        `bool`:
            ``True`` when the worksheet is visible, or when its
            visibility cannot be determined so that content is never
            dropped by accident.
    """
    book = getattr(excel_file, "book", None)
    if book is None:
        return True

    try:
        if hasattr(book, "sheetnames"):
            # openpyxl workbook.
            state = getattr(book[sheet_name], "sheet_state", "visible")
            return state == "visible"
        if hasattr(book, "sheet_by_name"):
            # xlrd book.
            return book.sheet_by_name(sheet_name).visibility == 0
    except Exception as e:  # pylint: disable=broad-except
        logger.warning(
            "Failed to read the visibility of sheet '%s': %s",
            sheet_name,
            e,
        )
    return True


def _iter_merged_ranges(worksheet: Any) -> Iterator[Any]:
    """Read merges from one worksheet without loading other sheets."""
    if not hasattr(worksheet, "_get_source"):
        merged = getattr(worksheet, "merged_cells", None)
        yield from getattr(merged, "ranges", ())
        return

    # ReadOnlyWorksheet omits merge metadata but exposes the sheet XML.
    from openpyxl.worksheet.cell_range import CellRange
    from openpyxl.xml.constants import SHEET_MAIN_NS
    from openpyxl.xml.functions import iterparse

    merge_tag = f"{{{SHEET_MAIN_NS}}}mergeCell"
    with worksheet._get_source() as source:
        for _, element in iterparse(source):
            if element.tag == merge_tag:
                yield CellRange(element.attrib["ref"])
            element.clear()


def _fill_merged_cells(
    df: Any,
    worksheet: Any = None,
    xls_sheet: Any = None,
) -> None:
    """Copy the value of each merged range's top-left cell into every
    cell the range covers.

    Excel keeps the value of a merged range only in its top-left cell,
    so pandas leaves the other cells of the range empty: a header merged
    across three columns would lose its label in two of them. The ranges
    are read from the openpyxl worksheet or the xlrd sheet. Both
    sources are optional.

    Args:
        df (`pandas.DataFrame`):
            Sheet data read with ``header=None``, modified in place.
        worksheet (`Any`, defaults to ``None``):
            An openpyxl worksheet, or ``None``.
        xls_sheet (`Any`, defaults to ``None``):
            An xlrd sheet, or ``None``.
    """
    n_rows, n_cols = df.shape
    # Zero-based, half-open ``(row, column, row_end, column_end)`` ranges.
    ranges: list[tuple[int, int, int, int]] = []

    for cell_range in _iter_merged_ranges(worksheet):
        try:
            ranges.append(
                (
                    int(cell_range.min_row) - 1,
                    int(cell_range.min_col) - 1,
                    int(cell_range.max_row),
                    int(cell_range.max_col),
                ),
            )
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("Failed to read a merged cell range: %s", e)

    for rlo, rhi, clo, chi in getattr(xls_sheet, "merged_cells", None) or []:
        ranges.append((int(rlo), int(clo), int(rhi), int(chi)))

    for row, col, row_end, col_end in ranges:
        if row >= n_rows or col >= n_cols:
            continue
        df.iloc[
            row : min(row_end, n_rows),
            col : min(col_end, n_cols),
        ] = df.iat[row, col]


def _hidden_rows_and_columns(
    worksheet: Any = None,
    xls_sheet: Any = None,
) -> tuple[set[int], set[int]]:
    """Collect the hidden rows and columns of a worksheet.

    Excel stores hidden rows and columns as worksheet dimension
    attributes: openpyxl exposes them through ``row_dimensions`` /
    ``column_dimensions`` (where one column dimension may span a
    range of columns), and xlrd through ``rowinfo_map`` /
    ``colinfo_map``. Both sources are optional; whatever is not
    available contributes no hidden positions, so content is never
    dropped by accident.

    Args:
        worksheet (`Any`, defaults to ``None``):
            An openpyxl worksheet, or ``None``.
        xls_sheet (`Any`, defaults to ``None``):
            An xlrd sheet opened with ``formatting_info=True``, or
            ``None``.

    Returns:
        `tuple[set[int], set[int]]`:
            Zero-based hidden row positions and hidden column
            positions.
    """
    rows: set[int] = set()
    columns: set[int] = set()
    if worksheet is not None:
        for key, dimension in getattr(worksheet, "row_dimensions", {}).items():
            if not getattr(dimension, "hidden", False):
                continue
            first = getattr(dimension, "min", None) or key
            last = getattr(dimension, "max", None) or key
            rows.update(range(int(first) - 1, int(last)))
        for dimension in getattr(worksheet, "column_dimensions", {}).values():
            if not getattr(dimension, "hidden", False):
                continue
            columns.update(range(dimension.min - 1, dimension.max))
    if xls_sheet is not None:
        for key, info in getattr(xls_sheet, "rowinfo_map", {}).items():
            if getattr(info, "hidden", False):
                rows.add(int(key))
        for key, info in getattr(xls_sheet, "colinfo_map", {}).items():
            if getattr(info, "hidden", False):
                columns.add(int(key))
    return rows, columns


class ExcelParser(ParserBase):
    """Parser for Excel ``.xlsx``, ``.xlsm`` and ``.xls`` files.

    Each sheet is scanned for tabular data and (optionally) images.
    Tables are rendered as Markdown pipe-tables or JSON arrays; images
    are emitted as standalone :class:`DataBlock` sections, including on
    sheets without cell values. Header-only tables are preserved.
    Workbook macros are not executed.

    When ``separate_sheet=True`` each sheet becomes a batch of
    sections that never intermix with other sheets, making it possible
    for a downstream chunker to keep sheets apart.

    When ``visible_sheets_only=True`` hidden and very hidden
    worksheets are skipped, so only the sheets a reader sees in the
    workbook are indexed. When ``fill_merged_cells=True`` the value of a
    merged range is repeated in every cell it covers, so a label merged
    across several columns is not lost from the columns after the first
    one. When ``visible_cells_only=True`` hidden rows and hidden columns
    are skipped as well; cell coordinates then keep referring to their
    original worksheet positions.

    .. note:: The table content can be extracted in Markdown or JSON format.

        **Markdown format example** (``include_cell_coordinates=False``):

        .. code-block:: text

            | Name  | Age | City     |
            |-------|-----|----------|
            | Alice | 25  | New York |

        **JSON format example** (``include_cell_coordinates=True``):

        .. code-block:: json

            {"A1": "Name", "B1": "Age", "C1": "City"}
            {"A2": "Alice", "B2": "25", "C2": "New York"}
    """

    supported_media_types: list[str] = list(EXCEL_MEDIA_TYPES.values())

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return the supported Excel file extensions."""
        return sorted(EXCEL_MEDIA_TYPES)

    def __init__(
        self,
        include_sheet_names: bool = True,
        include_cell_coordinates: bool = False,
        include_image: bool = False,
        separate_sheet: bool = False,
        table_format: Literal["markdown", "json"] = "markdown",
        visible_sheets_only: bool = False,
        fill_merged_cells: bool = False,
        visible_cells_only: bool = False,
    ) -> None:
        """Initialize the Excel parser.

        Args:
            include_sheet_names (`bool`, defaults to ``True``):
                Whether to prepend each sheet's name as a header.
            include_cell_coordinates (`bool`, defaults to ``False``):
                Whether to include cell coordinates (e.g. ``[A1]``) in
                the rendered table.
            include_image (`bool`, defaults to ``False``):
                Whether to extract and include embedded images.
                Requires ``openpyxl``.
            separate_sheet (`bool`, defaults to ``False``):
                If ``True``, images and table text from different
                sheets are never combined into the same section.
            table_format (`Literal["markdown", "json"]``, defaults to
                ``"markdown"``):
                How to render tables.
            visible_sheets_only (`bool`, defaults to ``False``):
                If ``True``, skip hidden and very hidden worksheets
                instead of indexing every worksheet.
            fill_merged_cells (`bool`, defaults to ``False``):
                If ``True``, repeat the value of a merged cell range in
                every cell the range covers. Requires ``openpyxl`` for
                ``.xlsx`` files.
            visible_cells_only (`bool`, defaults to ``False``):
                If ``True``, skip hidden rows and hidden columns of
                every worksheet instead of indexing every cell. Cell
                coordinates still refer to the original worksheet
                positions.

        Raises:
            `ValueError`: If ``table_format`` is not ``"markdown"``
                or ``"json"``.
        """
        if table_format not in ("markdown", "json"):
            raise ValueError(
                "The table_format must be one of 'markdown' or 'json', "
                f"got {table_format!r}.",
            )
        self.include_sheet_names = include_sheet_names
        self.include_cell_coordinates = include_cell_coordinates
        self.include_image = include_image
        self.separate_sheet = separate_sheet
        self.table_format = table_format
        self.visible_sheets_only = visible_sheets_only
        self.fill_merged_cells = fill_merged_cells
        self.visible_cells_only = visible_cells_only

    async def parse(
        self,
        file: bytes | str,
        filename: str,
    ) -> list[Section]:
        """Parse an Excel file into a list of :class:`Section` objects.

        Args:
            file (`bytes | str`):
                Either the raw Excel bytes, or a filesystem path to
                the Excel file.
            filename (`str`):
                The source filename, copied into each Section's
                :attr:`Section.source`.

        Returns:
            `list[Section]`:
                Sections in sheet order; hidden worksheets are
                skipped when ``visible_sheets_only=True`` and hidden
                rows / columns when ``visible_cells_only=True``.  When
                ``separate_sheet=True``,
                text sections carry ``{"sheet": "<name>"}`` metadata
                and image sections add
                ``{"media_type": "image/..."}``.  When
                ``separate_sheet=False`` (default), all text is merged
                into a single section with ``metadata={}``.

        Raises:
            `FileNotFoundError`: If ``file`` is a ``str`` pointing to
                a path that does not exist.
            `ImportError`: If :mod:`pandas` is not installed.
            `ValueError`: If the workbook or any worksheet cannot be parsed.
        """
        try:
            import pandas as pd
        except ImportError as e:
            raise ImportError(
                "Please install pandas to use the Excel parser. "
                "You can install it by `pip install pandas` (or "
                "`pip install agentscope[rag]`).",
            ) from e

        if isinstance(file, str):
            with open(file, "rb") as fp:
                file = fp.read()

        try:
            excel_file = pd.ExcelFile(io.BytesIO(file))
        except Exception as e:  # pylint: disable=broad-except
            raise ValueError(
                f"Failed to parse {filename!r} as Excel: {e}",
            ) from e

        workbook = None
        xls_book = None
        try:
            engine = getattr(excel_file, "engine", None)
            # Calamine handles both binary and ZIP-based Excel workbooks.
            is_xls = engine == "xlrd" or (
                engine == "calamine" and not is_zipfile(io.BytesIO(file))
            )
            reuse_read_only_book = (
                (self.include_image or self.fill_merged_cells)
                and self.visible_sheets_only
                and engine == "openpyxl"
            )
            needs_workbook = (
                self.include_image
                or self.fill_merged_cells
                or self.visible_cells_only
            )
            if reuse_read_only_book and not self.visible_cells_only:
                # A second, eager load would read hidden drawings too.
                workbook = excel_file.book
            elif needs_workbook and not is_xls:
                try:
                    from openpyxl import load_workbook

                    workbook = load_workbook(io.BytesIO(file))
                except ImportError:
                    logger.warning(
                        "openpyxl not available, image extraction, merged "
                        "cell filling and hidden row / column detection are "
                        "disabled.",
                    )
                except Exception as e:
                    logger.warning(
                        "Failed to load workbook for images, merged cells or "
                        "hidden rows and columns: %s",
                        e,
                    )
                    if reuse_read_only_book:
                        # The read-only workbook has no row or column
                        # dimensions, so hidden rows and columns are kept.
                        workbook = excel_file.book

            # xlrd only records merged cells and hidden rows / columns with
            # ``formatting_info=True``.
            if (self.fill_merged_cells or self.visible_cells_only) and is_xls:
                try:
                    import xlrd

                    xls_book = xlrd.open_workbook(
                        file_contents=file,
                        formatting_info=True,
                    )
                except Exception as e:  # pylint: disable=broad-except
                    logger.warning(
                        "Failed to read merged cells or hidden rows and "
                        "columns: %s",
                        e,
                    )

            sections: list[Section] = []

            for sheet_name in excel_file.sheet_names:
                if self.visible_sheets_only and not _sheet_is_visible(
                    excel_file,
                    sheet_name,
                ):
                    continue
                sheet_sections = self._parse_sheet(
                    excel_file,
                    sheet_name,
                    filename,
                    workbook,
                    xls_book,
                )
                sections.extend(sheet_sections)

            if not self.separate_sheet:
                sections = self._merge_text_sections(sections, filename)

            return sections
        finally:
            if workbook is not None and workbook is not excel_file.book:
                workbook.close()
            excel_file.close()

    # ------------------------------------------------------------------
    # Sheet-level parsing
    # ------------------------------------------------------------------

    def _parse_sheet(
        self,
        excel_file: Any,
        sheet_name: str,
        filename: str,
        workbook: Any = None,
        xls_book: Any = None,
    ) -> list[Section]:
        """Parse a single sheet and return its sections."""
        import pandas as pd

        sheet_sections: list[Section] = []

        try:
            # Keep cell text as-is instead of letting pandas infer types or NAs
            df = pd.read_excel(
                excel_file,
                sheet_name=sheet_name,
                header=None,
                dtype=object,
                keep_default_na=False,
            )
        except Exception as e:
            raise ValueError(
                f"Failed to parse sheet {sheet_name!r} in {filename!r}: {e}",
            ) from e

        # Keep the first row as cell data: pandas column labels would rename
        # duplicate headers and replace blank headers with "Unnamed: ...".
        if not df.empty:
            # Restore errors and distinct boolean/numeric cell values
            # before rendering. Other missing cells stay empty.
            try:
                _restore_native_excel_values(df, excel_file, sheet_name)
            except Exception as e:
                logger.warning(
                    "Failed to restore native Excel values in sheet '%s': "
                    "%s",
                    sheet_name,
                    e,
                )
            worksheet = workbook[sheet_name] if workbook else None
            xls_sheet = (
                xls_book.sheet_by_name(sheet_name) if xls_book else None
            )

            if self.fill_merged_cells:
                try:
                    _fill_merged_cells(df, worksheet, xls_sheet)
                except Exception as e:  # pylint: disable=broad-except
                    logger.warning(
                        "Failed to fill merged cells in sheet '%s': %s",
                        sheet_name,
                        e,
                    )

            row_positions = [int(index) for index in df.index]
            column_positions = [int(label) for label in df.columns]

            if self.visible_cells_only:
                rows, columns = _hidden_rows_and_columns(
                    worksheet,
                    xls_sheet,
                )
                if rows or columns:
                    df = df.drop(
                        index=sorted(rows),
                        columns=sorted(columns),
                        errors="ignore",
                    )
                    row_positions = [int(index) for index in df.index]
                    column_positions = [int(label) for label in df.columns]

            table_data = [] if df.empty else _extract_table_data(df)

            if self.table_format == "markdown":
                table_text = self._table_to_markdown(
                    table_data,
                    sheet_name,
                    row_positions,
                    column_positions,
                )
            else:
                table_text = self._table_to_json(
                    table_data,
                    sheet_name,
                    row_positions,
                    column_positions,
                )

            if table_text:
                sheet_sections.append(
                    Section(
                        content=TextBlock(text=table_text),
                        source=filename,
                        metadata={"sheet": sheet_name},
                    ),
                )

        if self.include_image and workbook is not None:
            try:
                worksheet = workbook[sheet_name]
                images = _extract_images_from_worksheet(
                    worksheet,
                    filename,
                )
                images.sort(key=lambda x: x[0])

                for _row, block in images:
                    sheet_sections.append(
                        Section(
                            content=block,
                            source=filename,
                            metadata={
                                "sheet": sheet_name,
                                "media_type": block.source.media_type,
                            },
                        ),
                    )
            except Exception as e:
                logger.warning(
                    "Failed to extract images from sheet '%s': %s",
                    sheet_name,
                    e,
                )

        return sheet_sections

    # ------------------------------------------------------------------
    # Cross-sheet merging
    # ------------------------------------------------------------------

    @staticmethod
    def _merge_text_sections(
        sections: list[Section],
        filename: str,
    ) -> list[Section]:
        """Merge all text sections into a single section.

        When ``separate_sheet=False`` (default), text from all sheets
        is concatenated into one :class:`Section` so a downstream
        chunker may create chunks that span sheet boundaries.  Image
        sections are kept unchanged and appended after the merged text.
        """
        text_parts: list[str] = []
        non_text: list[Section] = []
        for section in sections:
            if isinstance(section.content, TextBlock):
                text_parts.append(section.content.text)
            else:
                non_text.append(section)

        result: list[Section] = []
        if text_parts:
            result.append(
                Section(
                    content=TextBlock(text="\n".join(text_parts)),
                    source=filename,
                    metadata={},
                ),
            )
        result.extend(non_text)
        return result

    # ------------------------------------------------------------------
    # Table rendering
    # ------------------------------------------------------------------

    def _table_to_markdown(
        self,
        table_data: list[list[str]],
        sheet_name: str,
        row_positions: list[int] | None = None,
        column_positions: list[int] | None = None,
    ) -> str:
        """Render table data as Markdown with optional sheet header and
        cell coordinates.

        ``row_positions`` / ``column_positions`` map each rendered row /
        column to its zero-based position in the worksheet, so that cell
        coordinates stay correct after hidden rows or columns were
        dropped. They default to the rendered positions.
        """
        if not table_data or not table_data[0]:
            return ""

        lines: list[str] = []

        if self.include_sheet_names:
            lines.append(f"Sheet: {sheet_name}")

        num_cols = len(table_data[0])
        if row_positions is None:
            row_positions = list(range(len(table_data)))
        if column_positions is None:
            column_positions = list(range(num_cols))

        def _fmt(cell: str, row_idx: int, col_idx: int) -> str:
            escaped = _format_markdown_table_cell(cell.strip())
            if self.include_cell_coordinates:
                coord = (
                    f"{_get_excel_column_name(column_positions[col_idx])}"
                    f"{row_positions[row_idx] + 1}"
                )
                return f"[{coord}] {escaped}"
            return escaped

        header = [_fmt(c, 0, ci) for ci, c in enumerate(table_data[0])]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * num_cols) + " |")

        for ri, row in enumerate(table_data[1:], start=1):
            padded = list(row) + [""] * max(0, num_cols - len(row))
            cells = [_fmt(c, ri, ci) for ci, c in enumerate(padded[:num_cols])]
            lines.append("| " + " | ".join(cells) + " |")

        return "\n".join(lines) + "\n"

    def _table_to_json(
        self,
        table_data: list[list[str]],
        sheet_name: str,
        row_positions: list[int] | None = None,
        column_positions: list[int] | None = None,
    ) -> str:
        """Render table data as JSON with optional sheet header and cell
        coordinates.

        ``row_positions`` / ``column_positions`` map each rendered row /
        column to its zero-based position in the worksheet, so that cell
        coordinates stay correct after hidden rows or columns were
        dropped. They default to the rendered positions.
        """
        parts: list[str] = []
        if row_positions is None:
            row_positions = list(range(len(table_data)))
        if column_positions is None:
            column_positions = list(
                range(max((len(r) for r in table_data), default=0)),
            )

        if self.include_sheet_names:
            parts.append(f"Sheet: {sheet_name}")

        parts.append(
            "<system-info>A table loaded as a JSON array:</system-info>",
        )

        for ri, row in enumerate(table_data):
            if self.include_cell_coordinates:
                row_dict = {
                    f"{_get_excel_column_name(column_positions[ci])}"
                    f"{row_positions[ri] + 1}": cell
                    for ci, cell in enumerate(row)
                }
                parts.append(json.dumps(row_dict, ensure_ascii=False))
            else:
                parts.append(json.dumps(row, ensure_ascii=False))

        return "\n".join(parts)
