# -*- coding: utf-8 -*-
"""In-memory fixtures shared by parser and index worker tests."""
import base64
import io
from datetime import date
from typing import Any

from agentscope.rag import Chunk, Section


# Smallest valid PNG ever — a single transparent pixel.  Used wherever
# a test needs "some image bytes" without depending on Pillow.
_PNG_PIXEL: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgAAIAAAUA"
    "AarVyFEAAAAASUVORK5CYII=",
)
_PNG_PIXEL_B64: str = base64.b64encode(_PNG_PIXEL).decode("utf-8")


def _make_pdf(pages: list[str]) -> bytes:
    """Render the supplied page strings to a PDF in memory."""
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for page in pages:
        pdf.drawString(72, 720, page)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _dump_pdf_text(item: Section | Chunk) -> dict[str, Any]:
    """Allow one optional page-final newline across pypdf versions."""
    result = item.model_dump()
    content = result["content"]
    content["text"] = content["text"].removesuffix("\n")
    return result


def _make_pdf_with_images(
    pages: list[tuple[str, list[bytes]]],
) -> bytes:
    """Render PDF pages with optional text and embedded images.

    Each page is a ``(text, images)`` pair; ``text`` may be empty and
    the same image bytes may be drawn several times on a page.
    """
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text, images in pages:
        pdf.drawString(72, 720, text)
        for index, image in enumerate(images):
            pdf.drawImage(
                ImageReader(io.BytesIO(image)),
                72 + 90 * index,
                500,
                64,
                64,
            )
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def _make_pptx_rich() -> bytes:
    """Build a richer PPTX with text, a table, and an embedded image.

    Slide 1: a single title text shape.
    Slide 2: a title text shape, a 2x2 table, and a trailing text shape.
    Slide 3: an embedded PNG image only (blank title).
    """
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    blank_layout = prs.slide_layouts[5]

    slide1 = prs.slides.add_slide(blank_layout)
    slide1.shapes.title.text = "Hello"

    slide2 = prs.slides.add_slide(blank_layout)
    slide2.shapes.title.text = "Header"
    table = slide2.shapes.add_table(
        rows=2,
        cols=2,
        left=Inches(1),
        top=Inches(2),
        width=Inches(4),
        height=Inches(1),
    ).table
    table.cell(0, 0).text = "A"
    table.cell(0, 1).text = "B"
    table.cell(1, 0).text = " 1 "
    table.cell(1, 1).text = " 2 "
    trailing = slide2.shapes.add_textbox(
        Inches(1),
        Inches(4),
        Inches(4),
        Inches(1),
    )
    trailing.text_frame.text = "Footer"

    slide3 = prs.slides.add_slide(blank_layout)
    slide3.shapes.title.text = ""  # blank title
    slide3.shapes.add_picture(
        io.BytesIO(_PNG_PIXEL),
        Inches(1),
        Inches(1),
        Inches(1),
        Inches(1),
    )

    buffer = io.BytesIO()
    prs.save(buffer)
    return buffer.getvalue()


def _make_pptx_with_image(image_bytes: bytes) -> bytes:
    """Build a PPTX containing a single picture on a blank slide."""
    from pptx import Presentation

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_picture(io.BytesIO(image_bytes), 0, 0)
    buffer = io.BytesIO()
    presentation.save(buffer)
    return buffer.getvalue()


def _make_xls_native_values() -> bytes:
    """Build an XLS with native errors and both boolean/number orderings."""
    import xlwt

    book = xlwt.Workbook()
    date_style = xlwt.easyxf(num_format_str="yyyy-mm-dd")
    for name, values in (
        ("booleans-first", (True, 1, False, 0)),
        ("numbers-first", (1, True, 0, False)),
    ):
        sheet = book.add_sheet(name)
        for col, header in enumerate(("value", "error", "control")):
            sheet.write(0, col, header)
        for row, value in enumerate((*values, 1.25), start=1):
            sheet.write(row, 0, value)
        sheet.write(6, 0, date(2025, 3, 4), date_style)
        sheet.row(7).set_cell_text(0, "")

        # Use BIFF codes because xlwt maps "#VALUE!" to the "#NUM!" code.
        for row, code in enumerate((0, 7, 15, 23, 29, 36, 42), start=1):
            sheet.row(row).set_cell_error(1, code)
        for row, text in enumerate(("00123", "NA", "#DIV/0!"), start=1):
            sheet.write(row, 2, text)

    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _make_xlsx_simple(
    sheets: dict[str, list[list[str]]],
) -> bytes:
    """Build an XLSX in memory from a dict of sheet_name → rows.

    Each row is a list of cell strings; the first row becomes the
    header in pandas.
    """
    import pandas as pd

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, rows in sheets.items():
            if rows:
                df = pd.DataFrame(rows[1:], columns=rows[0])
            else:
                df = pd.DataFrame()
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    return buffer.getvalue()
