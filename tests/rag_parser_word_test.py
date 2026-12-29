# -*- coding: utf-8 -*-
"""Tests for Word document parsing."""
import base64
import io
import json
import os
import zipfile
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

from rag_parser_test_support.fixtures import _PNG_PIXEL, _PNG_PIXEL_B64
from utils import AnyString

from agentscope.message import DataBlock
from agentscope.rag import WordParser


# A single-pixel GIF, for tests that need a second, different image.
_GIF_PIXEL: bytes = base64.b64decode(
    "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7",
)
_GIF_PIXEL_B64: str = base64.b64encode(_GIF_PIXEL).decode("utf-8")


def _make_docx_simple(paragraphs: list[str]) -> bytes:
    """Build a DOCX in memory with plain text paragraphs."""
    from docx import Document as DocxDocument

    doc = DocxDocument()
    for text in paragraphs:
        doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _append_tracked_move(paragraph: Any) -> None:
    """Add a complete move pair with text between its two locations."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    fragment = parse_xml(
        f'<w:p {nsdecls("w")}>'
        '<w:moveToRangeStart w:id="0" w:name="move1" '
        'w:author="Example" w:date="2026-11-16T00:00:00Z"/>'
        '<w:moveTo w:id="1" w:author="Example">'
        '<w:r><w:t xml:space="preserve">Moved sentence. </w:t></w:r>'
        '</w:moveTo><w:moveToRangeEnd w:id="0"/>'
        "<w:r><w:t>Other sentence.</w:t></w:r>"
        '<w:moveFromRangeStart w:id="2" w:name="move1" '
        'w:author="Example" w:date="2026-11-16T00:00:00Z"/>'
        '<w:moveFrom w:id="3" w:author="Example">'
        '<w:r><w:t xml:space="preserve">Moved sentence. </w:t>'
        "<w:tab/><w:br/></w:r>"
        '</w:moveFrom><w:moveFromRangeEnd w:id="2"/>'
        "</w:p>",
    )
    for element in list(fragment):
        paragraph.append(element)


def _document_bytes(document: Any) -> bytes:
    """Serialize an in-memory DOCX fixture."""
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _delete_paragraph_mark(paragraph: Any, index: int = 1) -> None:
    """Track deletion of the mark at the end of a Word paragraph."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    paragraph._p.get_or_add_pPr().append(  # pylint: disable=protected-access
        parse_xml(
            f'<w:rPr {nsdecls("w")}>'
            f'<w:del w:id="{index}" w:author="Test"/></w:rPr>',
        ),
    )


def _mark_row_deleted(row: Any, index: int) -> None:
    """Mark a Word table row as deleted with change tracking."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    row._tr.get_or_add_trPr().append(  # pylint: disable=protected-access
        parse_xml(f'<w:del {nsdecls("w")} w:id="{index}" w:author="Test"/>'),
    )


def _mark_cell_deleted(cell: Any, index: int) -> None:
    """Mark a cell as deleted without clearing its original contents."""
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    cell._tc.get_or_add_tcPr().append(  # pylint: disable=protected-access
        parse_xml(
            f'<w:cellDel {nsdecls("w")} w:id="{index}" w:author="Test"/>',
        ),
    )


def _make_docx_with_table() -> bytes:
    """Build a DOCX with a paragraph, a 2x2 table, and a trailing
    paragraph."""
    from docx import Document as DocxDocument

    doc = DocxDocument()
    doc.add_paragraph("Before table")

    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "A"
    table.cell(0, 1).text = "B"
    table.cell(1, 0).text = "1"
    table.cell(1, 1).text = "2"

    doc.add_paragraph("After table")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_docx_with_nested_table() -> bytes:
    """Build a DOCX whose outer table cell contains a nested table.

    A nested ``w:tbl`` lives inside the outer ``w:tc``, so its paragraphs are
    not direct children of that cell.
    """
    from docx import Document as DocxDocument

    doc = DocxDocument()
    doc.add_paragraph("Before table")

    outer = doc.add_table(rows=1, cols=1)
    outer_cell = outer.cell(0, 0)
    outer_cell.text = "Outer cell"

    nested = outer_cell.add_table(rows=1, cols=1)
    nested.cell(0, 0).text = "Nested cell"

    doc.add_paragraph("After table")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_docx_with_special_table_cells() -> bytes:
    """Build a DOCX table with pipes and a multi-line cell."""
    from docx import Document as DocxDocument

    doc = DocxDocument()
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "A|B"
    table.cell(0, 1).text = r"Path \| label"
    table.cell(1, 0).text = "1|2"
    table.cell(1, 1).text = "Line 1\nLine 2"

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


_DOCX_TEXT_BOX_NS = " ".join(
    f'xmlns:{prefix}="{uri}"'
    for prefix, uri in (
        ("w", "http://schemas.openxmlformats.org/wordprocessingml/2006/main"),
        ("mc", "http://schemas.openxmlformats.org/markup-compatibility/2006"),
        (
            "wps",
            "http://schemas.microsoft.com/office/word/2010/"
            "wordprocessingShape",
        ),
        ("a", "http://schemas.openxmlformats.org/drawingml/2006/main"),
        (
            "wp",
            "http://schemas.openxmlformats.org/drawingml/2006/"
            "wordprocessingDrawing",
        ),
        ("v", "urn:schemas-microsoft-com:vml"),
    )
)

_DOCX_MODERN_TEXT_BOX = """
<w:p {ns}>
  <w:r><w:t>{before}</w:t></w:r>
  <w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">
    <wp:extent cx="2743200" cy="914400"/>
    <wp:docPr id="1" name="Text Box 1"/>
    <a:graphic><a:graphicData
        uri="http://schemas.microsoft.com/office/word/2010/\
wordprocessingShape">
      <wps:wsp><wps:txbx><w:txbxContent>
        <w:p><w:r><w:t>{inside}</w:t></w:r></w:p>
      </w:txbxContent></wps:txbx></wps:wsp>
    </a:graphicData></a:graphic>
  </wp:inline></w:drawing></w:r>
</w:p>
"""

_DOCX_TEXT_BOX_WITH_VML_FALLBACK = """
<w:p {ns}>
  <w:r><w:t>{before}</w:t></w:r>
  <w:r><mc:AlternateContent>
    <mc:Choice Requires="wps"><w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="2743200" cy="914400"/>
        <wp:docPr id="1" name="Text Box 1"/>
        <a:graphic><a:graphicData
            uri="http://schemas.microsoft.com/office/word/2010/\
wordprocessingShape">
          <wps:wsp><wps:txbx><w:txbxContent>
            <w:p><w:r><w:t>{inside}</w:t></w:r></w:p>
          </w:txbxContent></wps:txbx></wps:wsp>
        </a:graphicData></a:graphic>
      </wp:inline></w:drawing></mc:Choice>
    <mc:Fallback><w:pict>
      <v:shape id="_x0000_s1026" type="#_x0000_t202"><v:textbox>
        <w:txbxContent>
          <w:p><w:r><w:t>{inside}</w:t></w:r></w:p>
        </w:txbxContent>
      </v:textbox></v:shape>
    </w:pict></mc:Fallback>
  </mc:AlternateContent></w:r>
</w:p>
"""


def _make_docx_with_text_box(
    template: str,
    before: str = "Paragraph text",
    inside: str = "Callout",
    text_box_count: int = 1,
    blank_after: bool = False,
) -> bytes:
    """Build a paragraph anchoring independently created text boxes."""
    import docx
    from lxml import etree

    document = docx.Document()
    body = document.element.body
    xml = template.format(
        ns=_DOCX_TEXT_BOX_NS,
        before=before,
        inside=inside,
    ).strip()
    paragraph = etree.fromstring(xml)
    for _ in range(1, text_box_count):
        # Each template ends with the run that anchors its text box.
        paragraph.append(etree.fromstring(xml)[-1])
    body.insert(len(body) - 1, paragraph)
    if blank_after:
        document.add_paragraph()
    document.add_paragraph("After")
    return _document_bytes(document)


def _make_docx_with_table_text_box(
    template: str,
    more_text: str = "",
) -> bytes:
    """Build a DOCX table whose second cell anchors a text box.

    *template* is one of the text-box paragraphs above; the box reads
    "Callout". With *more_text*, a plain paragraph follows in the cell.
    """
    import docx
    from lxml import etree

    document = docx.Document()
    box_paragraph = template.format(
        ns=_DOCX_TEXT_BOX_NS,
        before="Cell text",
        inside="Callout",
    ).strip()
    more = f"<w:p><w:r><w:t>{more_text}</w:t></w:r></w:p>" if more_text else ""
    table = etree.fromstring(
        f"<w:tbl {_DOCX_TEXT_BOX_NS}><w:tblGrid><w:gridCol/><w:gridCol/>"
        "</w:tblGrid><w:tr><w:tc><w:p><w:r><w:t>Note</w:t></w:r></w:p></w:tc>"
        f"<w:tc>{box_paragraph}{more}</w:tc></w:tr></w:tbl>",
    )
    body = document.element.body
    body.insert(len(body) - 1, table)
    document.add_paragraph("After")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _expected_word_sections(text: str) -> list[dict]:
    """Return the complete expected output for a single Word text section."""
    return [
        {
            "content": {
                "type": "text",
                "text": text,
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
            "source": "demo.docx",
            "metadata": {},
        },
    ]


def _make_docx_with_image() -> bytes:
    """Build a DOCX with a paragraph and an embedded PNG image."""
    from docx import Document as DocxDocument
    from docx.shared import Inches

    doc = DocxDocument()
    doc.add_paragraph("Text before image")
    doc.add_picture(io.BytesIO(_PNG_PIXEL), width=Inches(1))
    doc.add_paragraph("Text after image")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_docx_with_image_in_table_cell() -> bytes:
    """Build a DOCX whose 1x1 table cell contains text and an embedded
    PNG image."""
    from docx import Document as DocxDocument
    from docx.shared import Inches

    doc = DocxDocument()
    doc.add_paragraph("Before table")
    table = doc.add_table(rows=1, cols=1)
    cell = table.cell(0, 0)
    cell.text = "see screenshot"
    cell.add_paragraph().add_run().add_picture(
        io.BytesIO(_PNG_PIXEL),
        width=Inches(1),
    )
    doc.add_paragraph("After table")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_docx_with_image_in_table_text_box() -> bytes:
    """Build a DOCX with an image nested in a table-cell text box."""
    from docx import Document as DocxDocument
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    from docx.shared import Inches

    doc = DocxDocument()
    doc.add_paragraph("Before table")
    cell = doc.add_table(rows=1, cols=1).cell(0, 0)
    outer_paragraph = cell.paragraphs[0]

    image_paragraph = cell.add_paragraph()
    image_paragraph.add_run().add_picture(
        io.BytesIO(_PNG_PIXEL),
        width=Inches(1),
    )
    image_element = image_paragraph._p  # pylint: disable=protected-access
    image_element.getparent().remove(image_element)

    text_box_run = parse_xml(
        f"<w:r {nsdecls('w')} "
        f'xmlns:v="urn:schemas-microsoft-com:vml">'
        f"<w:pict><v:shape><v:textbox>"
        f"<w:txbxContent/>"
        f"</v:textbox></v:shape></w:pict>"
        f"</w:r>",
    )
    text_box_content = text_box_run.find(
        ".//" + qn("w:txbxContent"),
    )
    assert text_box_content is not None
    text_box_content.append(image_element)
    outer_paragraph._p.append(  # pylint: disable=protected-access
        text_box_run,
    )
    doc.add_paragraph("After table")

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


_DOCX_PICTURE_NS = (
    f"{_DOCX_TEXT_BOX_NS} "
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/'
    'relationships" '
    'xmlns:wpg="http://schemas.microsoft.com/office/word/2010/'
    'wordprocessingGroup"'
)

# An inline DrawingML picture of the image related as ``{rid}``.
_DOCX_PICTURE = """
<w:drawing {ns}><wp:inline distT="0" distB="0" distL="0" distR="0">
  <wp:extent cx="9525" cy="9525"/>
  <wp:docPr id="{shape_id}" name="Picture {shape_id}"/>
  <a:graphic><a:graphicData
      uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
    <pic:pic><pic:blipFill><a:blip r:embed="{rid}"/></pic:blipFill></pic:pic>
  </a:graphicData></a:graphic>
</wp:inline></w:drawing>
"""


def _make_docx_with_text_box_pictures(
    template: str,
    pictures: tuple[bytes, ...] = (_PNG_PIXEL,),
    *,
    in_table: bool = False,
    inside: str = "Caption",
) -> bytes:
    """Build a DOCX whose text box holds *pictures* after its text.

    *template* is one of the text-box paragraphs above. Every copy of the
    box gets the pictures, the ``mc:Fallback`` one included, as in a file
    saved by Word. With *in_table*, the paragraph is in a table cell.
    """
    import docx
    from docx.oxml.ns import qn
    from lxml import etree

    document = docx.Document()
    document.add_paragraph("Before")
    rel_ids = [
        document.part.get_or_add_image(io.BytesIO(picture))[0]
        for picture in pictures
    ]
    paragraph = etree.fromstring(
        template.format(
            ns=_DOCX_TEXT_BOX_NS,
            before="Figure 1",
            inside=inside,
        ).strip(),
    )
    for box in paragraph.iter(qn("w:txbxContent")):
        box_paragraph = box.find(qn("w:p"))
        for shape_id, rel_id in enumerate(rel_ids, start=100):
            run = etree.SubElement(box_paragraph, qn("w:r"))
            run.append(
                etree.fromstring(
                    _DOCX_PICTURE.format(
                        ns=_DOCX_PICTURE_NS,
                        shape_id=shape_id,
                        rid=rel_id,
                    ).strip(),
                ),
            )

    body = document.element.body
    if in_table:
        table = etree.fromstring(
            f"<w:tbl {_DOCX_TEXT_BOX_NS}><w:tblGrid><w:gridCol/></w:tblGrid>"
            "<w:tr><w:tc/></w:tr></w:tbl>",
        )
        table.find(f"{qn('w:tr')}/{qn('w:tc')}").append(paragraph)
        body.insert(len(body) - 1, table)
    else:
        body.insert(len(body) - 1, paragraph)
    document.add_paragraph("After")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _make_docx_with_alternate_picture(
    requires: str,
    choice: str,
    fallback: str,
) -> bytes:
    """Build a DOCX whose paragraph holds one ``mc:AlternateContent``.

    In *choice* and *fallback*, ``{rid}`` is replaced by the relationship
    id of an embedded PNG and ``{gif_rid}`` by that of an embedded GIF.
    """
    import docx
    from lxml import etree

    document = docx.Document()
    document.add_paragraph("Before")
    rel_id = document.part.get_or_add_image(io.BytesIO(_PNG_PIXEL))[0]
    gif_rel_id = document.part.get_or_add_image(io.BytesIO(_GIF_PIXEL))[0]
    paragraph = etree.fromstring(
        (
            f"<w:p {_DOCX_PICTURE_NS}><w:r><w:t>Figure 1</w:t></w:r>"
            f'<w:r><mc:AlternateContent><mc:Choice Requires="{requires}">'
            f"{choice}</mc:Choice><mc:Fallback>{fallback}</mc:Fallback>"
            "</mc:AlternateContent></w:r></w:p>"
        )
        .replace("{rid}", rel_id)
        .replace("{gif_rid}", gif_rel_id),
    )
    body = document.element.body
    body.insert(len(body) - 1, paragraph)
    document.add_paragraph("After")

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _expected_word_picture_sections(
    text: str,
    images: list[tuple[str, str]],
    *,
    after: str = "After",
) -> list[dict]:
    """Return the expected output: *text*, the images, then *after*.

    Each image is a ``(base64 data, media type)`` pair.
    """
    return [
        *_expected_word_sections(text),
        *(
            {
                "content": {
                    "type": "data",
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                    "source": {
                        "type": "base64",
                        "data": data,
                        "media_type": media_type,
                    },
                    "name": "demo.docx",
                },
                "source": "demo.docx",
                "metadata": {"media_type": media_type},
            }
            for data, media_type in images
        ),
        *_expected_word_sections(after),
    ]


_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _make_docx_content_control(*, wrapped: bool) -> bytes:
    """Build a DOCX whose middle content is in ``w:sdt``, or is plain.

    ``wrapped=True`` puts a paragraph, a table and a nested control
    inside a block-level content control, which is how Word writes an
    automatic table of contents; ``wrapped=False`` writes the same
    content directly under the body.

    Args:
        wrapped (`bool`):
            Whether the middle content is wrapped in ``w:sdt``.

    Returns:
        `bytes`:
            The DOCX bytes.
    """
    from docx import Document as DocxDocument
    from docx.oxml import parse_xml

    ns = f'xmlns:w="{_W_NS}"'
    heading = f"<w:p {ns}><w:r><w:t>Controlled heading</w:t></w:r></w:p>"
    table = (
        f"<w:tbl {ns}><w:tr>"
        "<w:tc><w:p><w:r><w:t>cell-a</w:t></w:r></w:p></w:tc>"
        "<w:tc><w:p><w:r><w:t>cell-b</w:t></w:r></w:p></w:tc>"
        "</w:tr></w:tbl>"
    )
    nested = f"<w:p {ns}><w:r><w:t>Nested control</w:t></w:r></w:p>"
    if wrapped:
        fragments = [
            f"<w:sdt {ns}><w:sdtContent>"
            f"{heading}{table}"
            f"<w:sdt><w:sdtContent>{nested}</w:sdtContent></w:sdt>"
            f"</w:sdtContent></w:sdt>",
        ]
    else:
        fragments = [heading, table, nested]

    doc = DocxDocument()
    doc.add_paragraph("Before.")
    after = doc.add_paragraph("After.")
    for fragment in fragments:
        # ``w:sectPr`` has to stay the last body child, so insert rather
        # than append.
        after._element.addprevious(  # pylint: disable=protected-access
            parse_xml(fragment),
        )

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_docx_table_content_control(wrapped: str | None) -> bytes:
    """Build a DOCX with a 3x2 table, part of it in a content control.

    Args:
        wrapped (`str | None`):
            Which part of the table to wrap in a ``w:sdt``: ``"row"`` (the
            last row, like a repeating section), ``"cell"`` (the first cell
            of the second row), ``"paragraph"`` (the paragraph of the second
            cell of the second row), or ``None`` for no content control.

    Returns:
        `bytes`:
            The DOCX bytes.
    """
    from docx import Document as DocxDocument
    from docx.oxml import parse_xml

    doc = DocxDocument()
    table = doc.add_table(rows=3, cols=2)
    for r, row in enumerate(
        [["Name", "Role"], ["Alice", "Engineer"], ["Bob", "Manager"]],
    ):
        for c, value in enumerate(row):
            table.cell(r, c).text = value

    rows = table._tbl.tr_lst  # pylint: disable=protected-access
    element = None
    if wrapped == "row":
        element = rows[2]
    elif wrapped == "cell":
        element = rows[1].tc_lst[0]
    elif wrapped == "paragraph":
        element = rows[1].tc_lst[1].p_lst[0]
    if element is not None:
        sdt = parse_xml(
            f'<w:sdt xmlns:w="{_W_NS}"><w:sdtContent/></w:sdt>',
        )
        element.addprevious(sdt)
        sdt[0].append(element)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
_WORD_MATH_NS = f'xmlns:w="{_W_NS}" xmlns:m="{_M_NS}"'


def _math_run(text: str) -> str:
    """Return an equation run (``m:r``) holding *text*."""
    return f"<m:r><m:t>{text}</m:t></m:r>"


def _word_run(text: str) -> str:
    """Return a text run (``w:r``) holding *text*."""
    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


# How Word stores E=mc^2: the exponent is an m:sSup, not a character.
_EQUATION_E_MC2 = (
    f"<m:oMath>{_math_run('E=m')}<m:sSup><m:e>{_math_run('c')}</m:e>"
    f"<m:sup>{_math_run('2')}</m:sup></m:sSup></m:oMath>"
)
_EQUATION_C = f"<m:oMath>{_math_run('c')}</m:oMath>"
# A display equation, on a line of its own.
_EQUATION_V = (
    f"<m:oMathPara><m:oMath>{_math_run('v=')}<m:f>"
    f"<m:num>{_math_run('d')}</m:num><m:den>{_math_run('t')}</m:den>"
    "</m:f></m:oMath></m:oMathPara>"
)
_EQUATION_SENTENCE = (
    f"{_word_run('The energy is ')}{_EQUATION_E_MC2}{_word_run(', where ')}"
    f"{_EQUATION_C}{_word_run(' is the speed of light.')}"
)


def _make_docx_with_equations(*paragraphs: str) -> bytes:
    """Build a DOCX whose body paragraphs hold the given w/m markup."""
    from docx import Document as DocxDocument
    from docx.oxml import parse_xml

    doc = DocxDocument()
    section_properties = doc.element.body[-1]
    for content in paragraphs:
        section_properties.addprevious(
            parse_xml(f"<w:p {_WORD_MATH_NS}>{content}</w:p>"),
        )
    return _document_bytes(doc)


# pylint: disable-next=too-many-public-methods
class WordParserTest(IsolatedAsyncioTestCase):
    """Behavioural coverage for :class:`WordParser`."""

    async def test_invalid_input_errors(self) -> None:
        """Missing paths and invalid documents use documented errors."""
        parser = WordParser()
        with self.assertRaises(FileNotFoundError):
            await parser.parse("/no/such/report.docx", "report.docx")

        with self.assertRaises(ValueError):
            await parser.parse(b"not a docx", "bad.docx")

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("notes.txt", "not a document")
        with self.assertRaises(ValueError):
            await parser.parse(buffer.getvalue(), "bad.docx")

    async def test_simple_paragraphs(self) -> None:
        """Plain paragraphs are merged into a single text Section."""
        docx_bytes = _make_docx_simple(["Hello", "World"])
        parser = WordParser(include_image=False)
        sections = await parser.parse(docx_bytes, "demo.docx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "Hello\nWorld",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_empty_paragraph_is_preserved_between_text(self) -> None:
        """A blank paragraph between text paragraphs remains a blank line."""
        docx_bytes = _make_docx_simple(
            ["Paragraph one.", "", "Paragraph two."],
        )
        sections = await WordParser(include_image=False).parse(
            docx_bytes,
            "demo.docx",
        )

        self.assertEqual(
            sections[0].content.text,
            "Paragraph one.\n\nParagraph two.",
        )

    async def test_consecutive_empty_paragraphs_are_preserved(self) -> None:
        """Consecutive blank paragraphs preserve each intervening line."""
        docx_bytes = _make_docx_simple(
            ["Paragraph one.", "", "", "Paragraph two."],
        )
        sections = await WordParser(include_image=False).parse(
            docx_bytes,
            "demo.docx",
        )

        self.assertEqual(
            sections[0].content.text,
            "Paragraph one.\n\n\nParagraph two.",
        )

    async def test_empty_paragraph_with_bookmark_is_preserved(self) -> None:
        """Word often leaves bookmarks (e.g. ``_GoBack``) on blank
        paragraphs, which are still blank lines."""
        from docx import Document as DocxDocument
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = DocxDocument()
        doc.add_paragraph("Paragraph one.")
        blank = doc.add_paragraph("")
        start = OxmlElement("w:bookmarkStart")
        start.set(qn("w:id"), "0")
        start.set(qn("w:name"), "_GoBack")
        end = OxmlElement("w:bookmarkEnd")
        end.set(qn("w:id"), "0")
        blank._element.append(start)  # pylint: disable=protected-access
        blank._element.append(end)  # pylint: disable=protected-access
        doc.add_paragraph("Paragraph two.")
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )

        self.assertEqual(
            sections[0].content.text,
            "Paragraph one.\n\nParagraph two.",
        )

    async def test_trailing_empty_paragraphs_do_not_add_newlines(self) -> None:
        """Trailing blank paragraphs do not leave a trailing newline."""
        docx_bytes = _make_docx_simple(["Paragraph one.", "", ""])
        sections = await WordParser(include_image=False).parse(
            docx_bytes,
            "demo.docx",
        )

        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].content.text, "Paragraph one.")

    async def test_deleted_text_with_and_without_paragraph_mark(self) -> None:
        """A blank line survives only when its paragraph mark survives."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        doc = DocxDocument()
        doc.add_paragraph("first")
        paragraph = doc.element.body.add_p()
        paragraph.append(
            parse_xml(
                f'<w:del {nsdecls("w")} w:id="1" w:author="test">'
                "<w:r><w:delText>gone</w:delText></w:r></w:del>",
            ),
        )
        doc.add_paragraph("third")
        for mark_deleted, expected in (
            (False, "first\n\nthird"),
            (True, "first\nthird"),
        ):
            with self.subTest(mark_deleted=mark_deleted):
                if mark_deleted:
                    paragraph.get_or_add_pPr().append(
                        parse_xml(
                            f'<w:rPr {nsdecls("w")}>'
                            '<w:del w:id="2" w:author="test"/></w:rPr>',
                        ),
                    )
                buffer = io.BytesIO()
                doc.save(buffer)
                sections = await WordParser(include_image=False).parse(
                    buffer.getvalue(),
                    "demo.docx",
                )
                self.assertEqual(
                    [s.content.text for s in sections],
                    [expected],
                )

    async def test_deleted_paragraph_marks_join_visible_text(self) -> None:
        """Join runs across deleted marks while keeping boundary spaces."""
        from docx import Document

        cases = (
            (["foo", "bar"], [0], "foobar"),
            (["foo", "bar"], [], "foo\nbar"),
            (["foo ", "bar"], [0], "foo bar"),
            (["foo", " bar"], [0], "foo bar"),
            (["foo ", " ", " bar"], [0, 1], "foo   bar"),
            (["foo", "bar"], [0, 1], "foobar"),
            (["one", "two", "three", "four"], [0, 1], "onetwothree\nfour"),
            (["one", "", "three"], [0], "one\nthree"),
            (["one", "", "three"], [1], "one\nthree"),
            (["one", "", "three"], [0, 1], "onethree"),
        )
        for texts, deleted, expected in cases:
            with self.subTest(texts=texts, deleted=deleted):
                doc = Document()
                for index, text in enumerate(texts):
                    paragraph = doc.add_paragraph(text)
                    if index in deleted:
                        _delete_paragraph_mark(paragraph, index)
                sections = await WordParser().parse(
                    _document_bytes(doc),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(expected),
                )

    async def test_paragraph_marks_across_range_markers(self) -> None:
        """Body-level bookmarks and comments do not create line breaks."""
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        # Place the start, the end, or both between the two paragraphs.
        for kind in ("bookmark", "commentRange"):
            for start_at, end_at in ((1, 3), (0, 2), (1, 2)):
                with self.subTest(kind=kind, start=start_at, end=end_at):
                    doc = Document()
                    first = doc.add_paragraph("foo")
                    doc.add_paragraph("bar")
                    start = OxmlElement(f"w:{kind}Start")
                    end = OxmlElement(f"w:{kind}End")
                    start.set(qn("w:id"), "2")
                    end.set(qn("w:id"), "2")
                    if kind == "bookmark":
                        start.set(qn("w:name"), "target")
                    doc.element.body.insert(start_at, start)
                    doc.element.body.insert(end_at, end)

                    original = _document_bytes(doc)
                    _delete_paragraph_mark(first)
                    for data, expected in (
                        (original, "foo\nbar"),
                        (_document_bytes(doc), "foobar"),
                    ):
                        sections = await WordParser().parse(
                            data,
                            "demo.docx",
                        )
                        self.assertEqual(
                            [section.model_dump() for section in sections],
                            _expected_word_sections(expected),
                        )

    async def test_deleted_paragraph_mark_before_table(self) -> None:
        """A table ends a pending paragraph join."""
        from docx import Document

        doc = Document()
        _delete_paragraph_mark(doc.add_paragraph("Before"))
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Cell"
        doc.add_paragraph("After")
        sections = await WordParser(separate_table=True).parse(
            _document_bytes(doc),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                *_expected_word_sections("Before"),
                *_expected_word_sections("| Cell |\n| --- |\n"),
                *_expected_word_sections("After"),
            ],
        )

    async def test_deleted_paragraph_mark_after_text_box(self) -> None:
        """A text-only drawing must not prevent a paragraph join."""
        from docx import Document

        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            doc = Document(io.BytesIO(_make_docx_with_text_box(template)))
            _delete_paragraph_mark(doc.paragraphs[0])
            data = _document_bytes(doc)
            expected = _expected_word_sections("Paragraph textAfter\nCallout")
            for include_image in (True, False):
                with self.subTest(shape=name, include_image=include_image):
                    parser = WordParser(include_image=include_image)
                    sections = await parser.parse(data, "demo.docx")
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        expected,
                    )

    async def test_deleted_paragraph_mark_after_picture(self) -> None:
        """Only an emitted picture separates the surrounding text."""
        from docx import Document

        doc = Document()
        paragraph = doc.add_paragraph("Before")
        paragraph.add_run().add_picture(io.BytesIO(_PNG_PIXEL))
        _delete_paragraph_mark(paragraph)
        doc.add_paragraph("After")
        data = _document_bytes(doc)

        sections = await WordParser().parse(data, "demo.docx")
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before",
                [(_PNG_PIXEL_B64, "image/png")],
            ),
        )
        sections = await WordParser(include_image=False).parse(
            data,
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("BeforeAfter"),
        )

    async def test_table_merges_by_default(self) -> None:
        """``separate_table=False`` merges the table into surrounding
        text."""
        docx_bytes = _make_docx_with_table()
        parser = WordParser(include_image=False, separate_table=False)
        sections = await parser.parse(docx_bytes, "demo.docx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Before table\n"
                            "| A | B |\n"
                            "| --- | --- |\n"
                            "| 1 | 2 |\n\n"
                            "After table"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "demo.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_markdown_table_escapes_special_cells(self) -> None:
        """Pipes and line breaks do not corrupt Markdown table rows."""
        docx_bytes = _make_docx_with_special_table_cells()
        parser = WordParser(include_image=False, separate_table=True)
        sections = await parser.parse(docx_bytes, "special.docx")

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
                    "source": "special.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_omitted_table_cells_keep_column_alignment(self) -> None:
        """Omitted cells must not shift columns or truncate later rows."""
        # python-docx has no public setter for omitted grid positions.
        # pylint: disable=protected-access
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = Document()
        table = doc.add_table(rows=4, cols=4)
        values = [
            ["unused", "B", "C", "unused"],
            ["a", "b", "c", "d"],
            ["unused", "wide", "unused", "last"],
            ["unused", "unused", "tail", "unused"],
        ]
        for row, cells in zip(table.rows, values):
            for cell, text in zip(row.cells, cells):
                cell.text = text
        table.cell(2, 1).merge(table.cell(2, 2)).text = "wide"
        for row, (before, after) in zip(
            table.rows,
            [(1, 1), (0, 0), (1, 0), (2, 1)],
        ):
            for tag, count, index in (
                ("w:gridBefore", before, 0),
                ("w:gridAfter", after, -1),
            ):
                if count:
                    for _ in range(count):
                        row._tr.remove(row._tr.tc_lst[index])
                    omitted = OxmlElement(tag)
                    omitted.set(qn("w:val"), str(count))
                    row._tr.get_or_add_trPr().append(omitted)
        buffer = io.BytesIO()
        doc.save(buffer)

        for table_format in ("markdown", "json"):
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    table_format=table_format,
                    separate_table=True,
                ).parse(buffer.getvalue(), "omitted.docx")
                self.assertEqual(len(sections), 1)
                text = sections[0].content.text
                if table_format == "markdown":
                    self.assertEqual(
                        text,
                        "|  | B | C |  |\n"
                        "| --- | --- | --- | --- |\n"
                        "| a | b | c | d |\n"
                        "|  | wide |  | last |\n"
                        "|  |  | tail |  |\n",
                    )
                else:
                    self.assertEqual(
                        json.loads(text.split("\n", 1)[1]),
                        [
                            ["", "B", "C", ""],
                            ["a", "b", "c", "d"],
                            ["", "wide", "", "last"],
                            ["", "", "tail", ""],
                        ],
                    )

    async def test_wide_rows_keep_all_cells_in_markdown(self) -> None:
        """Keep data cells beyond a short or empty header."""
        from docx import Document

        for width, header in ((1, "| H |  |"), (0, "|  |  |")):
            with self.subTest(header_width=width):
                doc = Document()
                table = doc.add_table(rows=2, cols=2)
                table.cell(0, 0).text = "H"
                table.cell(1, 0).text = "a"
                table.cell(1, 1).text = "b"
                row = table.rows[0]._tr  # pylint: disable=protected-access
                for cell in row.tc_lst[width:]:
                    row.remove(cell)

                sections = await WordParser(separate_table=True).parse(
                    _document_bytes(doc),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(
                        f"{header}\n| --- | --- |\n| a | b |\n",
                    ),
                )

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
        content = _document_bytes(doc)
        expected = {
            "markdown": "| Size | Price |\n| --- | --- |\n"
            "| Small<br>Medium<br>Large | $5<br><br>$9 |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Size", "Price"], '
            '["Small\\nMedium\\nLarge", "$5\\n\\n$9"]]',
        }
        for fmt, text in expected.items():
            with self.subTest(table_format=fmt):
                sections = await WordParser(table_format=fmt).parse(
                    content,
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(text),
                )

    async def test_empty_nested_table_does_not_add_blank_lines(self) -> None:
        """A nested table is a boundary even if all rows were deleted."""
        from docx import Document

        expected = {
            "markdown": "| Before<br>After |\n| --- |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Before\\nAfter"]]',
        }
        for deleted in (False, True):
            doc = Document()
            cell = doc.add_table(rows=1, cols=1).cell(0, 0)
            cell.text = "Before"
            nested = cell.add_table(rows=1, cols=1)
            if deleted:
                nested.cell(0, 0).text = "Hidden"
                _mark_row_deleted(nested.rows[0], 1)
            cell.add_paragraph("After")
            content = _document_bytes(doc)
            for fmt, text in expected.items():
                with self.subTest(deleted=deleted, table_format=fmt):
                    sections = await WordParser(table_format=fmt).parse(
                        content,
                        "demo.docx",
                    )
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        _expected_word_sections(text),
                    )

    async def test_nested_table_text_is_kept(self) -> None:
        """Text inside a table nested in another cell must survive parsing."""
        docx_bytes = _make_docx_with_nested_table()
        parser = WordParser(include_image=False, separate_table=False)
        sections = await parser.parse(docx_bytes, "nested.docx")

        self.assertListEqual(
            [section.model_dump() for section in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "Before table\n"
                        "| Outer cell<br>Nested cell |\n"
                        "| --- |\n\n"
                        "After table",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "nested.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_table_separated(self) -> None:
        """``separate_table=True`` isolates the table from surrounding
        paragraphs."""
        docx_bytes = _make_docx_with_table()
        parser = WordParser(include_image=False, separate_table=True)
        sections = await parser.parse(docx_bytes, "demo.docx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                *_expected_word_sections("Before table"),
                *_expected_word_sections(
                    "| A | B |\n| --- | --- |\n| 1 | 2 |\n",
                ),
                *_expected_word_sections("After table"),
            ],
        )

    async def test_table_json_format(self) -> None:
        """``table_format="json"`` emits JSON instead of Markdown."""
        docx_bytes = _make_docx_with_table()
        parser = WordParser(
            include_image=False,
            separate_table=True,
            table_format="json",
        )
        sections = await parser.parse(docx_bytes, "demo.docx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                *_expected_word_sections("Before table"),
                *_expected_word_sections(
                    "<system-info>A table loaded as a JSON "
                    "array:</system-info>\n"
                    '[["A", "B"], ["1", "2"]]',
                ),
                *_expected_word_sections("After table"),
            ],
        )

    async def test_tracked_deleted_table_row_is_dropped(self) -> None:
        """A row deleted with tracking is omitted, as Word renders it."""
        from docx import Document

        doc = Document()
        table = doc.add_table(rows=3, cols=2)
        values = [("Item", "Status"), ("Retired", "Old"), ("Pilot", "Active")]
        for row, pair in zip(table.rows, values):
            row.cells[0].text, row.cells[1].text = pair
        _mark_row_deleted(table.rows[1], 1)
        content = _document_bytes(doc)
        expected = {
            "markdown": "| Item | Status |\n| --- | --- |\n"
            "| Pilot | Active |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Item", "Status"], ["Pilot", "Active"]]',
        }
        for fmt, text in expected.items():
            with self.subTest(table_format=fmt):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=fmt,
                ).parse(content, "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(text),
                )

    async def test_tracked_deleted_column_is_dropped(self) -> None:
        """Skip deleted cells and their pictures, keeping the next column."""
        from docx import Document

        doc = Document()
        table = doc.add_table(rows=2, cols=3)
        for index, row in enumerate(table.rows):
            first, deleted, last = row.cells
            first.text = ("Name", "Alice")[index]
            deleted.text = ("Old price", "999")[index]
            last.text = ("Price", "12")[index]
            _mark_cell_deleted(deleted, index)
        old = table.cell(1, 1).paragraphs[0]
        current = table.cell(1, 2).paragraphs[0]
        old.add_run().add_picture(io.BytesIO(_GIF_PIXEL))
        current.add_run().add_picture(io.BytesIO(_PNG_PIXEL))
        doc.add_paragraph("After")
        content = _document_bytes(doc)
        expected = {
            "markdown": "| Name | Price |\n| --- | --- |\n| Alice | 12 |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Name", "Price"], ["Alice", "12"]]',
        }
        for fmt, text in expected.items():
            with self.subTest(table_format=fmt):
                sections = await WordParser(table_format=fmt).parse(
                    content,
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_picture_sections(
                        text,
                        [(_PNG_PIXEL_B64, "image/png")],
                    ),
                )

    async def test_deleted_cell_keeps_shared_grid_position(self) -> None:
        """Keep a slot used by another row, even for an empty live cell."""
        from docx import Document

        doc = Document()
        table = doc.add_table(rows=3, cols=3)
        for row, values in zip(
            table.rows,
            [
                ("Name", "Old", "Price"),
                ("Alice", "999", "12"),
                ("Bob", "", "20"),
            ],
        ):
            for cell, value in zip(row.cells, values):
                cell.text = value
        _mark_cell_deleted(table.cell(0, 1), 1)
        _mark_cell_deleted(table.cell(1, 1), 2)
        content = _document_bytes(doc)

        await self._check_table_formats(
            content,
            "| Name |  | Price |\n| --- | --- | --- |\n"
            "| Alice |  | 12 |\n| Bob |  | 20 |\n",
            [["Name", "", "Price"], ["Alice", "", "12"], ["Bob", "", "20"]],
        )

    async def test_deleted_cell_collapses_comparison_grid(self) -> None:
        """Word Compare widens the other row across a deleted grid slot."""
        # pylint: disable=protected-access
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = Document()
        table = doc.add_table(rows=2, cols=4)
        header, body = table.rows
        header.cells[0].text = "Name"
        header.cells[1].text = "Old"
        header.cells[2].text = "Price"
        _mark_cell_deleted(header.cells[1], 1)
        body.cells[0].merge(body.cells[1]).text = "Alice"
        body.cells[2].text = "999"
        body.cells[3].text = "12"
        header._tr.remove(header._tr.tc_lst[-1])
        after = OxmlElement("w:gridAfter")
        after.set(qn("w:val"), "1")
        header._tr.get_or_add_trPr().append(after)
        content = _document_bytes(doc)

        await self._check_table_formats(
            content,
            "| Name | Price |  |\n| --- | --- | --- |\n| Alice | 999 | 12 |\n",
            [["Name", "Price", ""], ["Alice", "999", "12"]],
        )

    async def _check_table_formats(
        self,
        content: bytes,
        markdown: str,
        rows: list[list[str]],
    ) -> None:
        """Check the entire table in both formats, including empty slots."""
        expected = {
            "markdown": markdown,
            "json": "<system-info>A table loaded as a JSON array:"
            "</system-info>\n" + json.dumps(rows),
        }
        for fmt, text in expected.items():
            with self.subTest(table_format=fmt):
                sections = await WordParser(table_format=fmt).parse(
                    content,
                    "demo.docx",
                )
                self.assertEqual([s.content.text for s in sections], [text])

    async def test_all_rows_deleted_keeps_text_together(self) -> None:
        """A fully deleted table emits no section or separator."""
        from docx import Document

        doc = Document(io.BytesIO(_make_docx_with_table()))
        for index, row in enumerate(doc.tables[0].rows):
            _mark_row_deleted(row, index)
        content = _document_bytes(doc)
        for fmt in ("markdown", "json"):
            for separate in (False, True):
                parser = WordParser(table_format=fmt, separate_table=separate)
                with self.subTest(table_format=fmt, separate_table=separate):
                    sections = await parser.parse(content, "demo.docx")
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        _expected_word_sections("Before table\nAfter table"),
                    )

    async def test_deleted_rows_hide_nested_text_and_pictures(self) -> None:
        """Read visible rows directly in a cell and inside its text box."""
        # pylint: disable=protected-access
        from docx import Document
        from docx.oxml import parse_xml

        doc = Document()
        deleted, header, visible = doc.add_table(rows=3, cols=1).rows
        header.cells[0].text = "Item"
        cell = visible.cells[0]
        cell.text = "Pilot"
        nested = cell.add_table(rows=2, cols=1)
        active = nested.cell(1, 0).paragraphs[0]
        active.text = "Active"
        active.add_run().add_picture(io.BytesIO(_PNG_PIXEL))
        for index, row in enumerate((deleted, nested.rows[0]), start=1):
            retired = row.cells[0].paragraphs[0]
            retired.text = "Retired"
            retired.add_run().add_picture(io.BytesIO(_GIF_PIXEL))
            _mark_row_deleted(row, index)
        doc.add_paragraph("After")
        direct = _document_bytes(doc)

        run = parse_xml(
            f"<w:r {_DOCX_TEXT_BOX_NS}><w:pict><v:shape><v:textbox>"
            "<w:txbxContent/></v:textbox></v:shape></w:pict></w:r>",
        )
        run.xpath(".//w:txbxContent")[0].append(nested._tbl)
        cell.paragraphs[0]._p.append(run)
        boxed = _document_bytes(doc)
        expected = {
            "markdown": "| Item |\n| --- |\n| Pilot<br>Active |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Item"], ["Pilot\\nActive"]]',
        }
        for fmt, text in expected.items():
            parser = WordParser(table_format=fmt)
            pictures = [(_PNG_PIXEL_B64, "image/png")]
            for name, content in (("cell", direct), ("text box", boxed)):
                with self.subTest(table_format=fmt, location=name):
                    sections = await parser.parse(content, "demo.docx")
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        _expected_word_picture_sections(text, pictures),
                    )

    async def test_image_emits_data_block(self) -> None:
        """Embedded images become DataBlock sections."""
        docx_bytes = _make_docx_with_image()
        parser = WordParser(include_image=True)
        sections = await parser.parse(docx_bytes, "rich.docx")

        data_sections = [s for s in sections if s.content.type == "data"]
        self.assertGreaterEqual(len(data_sections), 1)
        ds = data_sections[0]
        self.assertEqual(ds.source, "rich.docx")
        self.assertEqual(ds.content.name, "rich.docx")
        self.assertIn("media_type", ds.metadata)

    async def test_image_inside_table_cell_emits_data_block(self) -> None:
        """Images pasted into table cells are not dropped."""
        docx_bytes = _make_docx_with_image_in_table_cell()
        parser = WordParser(include_image=True)
        sections = await parser.parse(docx_bytes, "table.docx")

        data_sections = [s for s in sections if s.content.type == "data"]
        self.assertEqual(len(data_sections), 1)
        ds = data_sections[0]
        self.assertEqual(ds.source, "table.docx")
        self.assertEqual(ds.metadata["media_type"], "image/png")

        texts = [s.content.text for s in sections if s.content.type == "text"]
        joined = "\n".join(texts)
        self.assertIn("Before table", joined)
        self.assertIn("see screenshot", joined)
        self.assertIn("After table", joined)

    async def test_custom_xml_row_keeps_only_visible_pictures(self) -> None:
        """Picture extraction is independent of the table's text rows."""
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = Document(io.BytesIO(_make_docx_with_image_in_table_cell()))
        row = doc.tables[0].rows[0]
        row.cells[0].paragraphs[0].clear()
        wrapper = OxmlElement("w:customXml")
        wrapper.set(qn("w:element"), "record")
        element = row._tr  # pylint: disable=protected-access
        element.addprevious(wrapper)
        wrapper.append(element)
        visible = _document_bytes(doc)
        _mark_row_deleted(row, 1)
        deleted = _document_bytes(doc)

        for fmt in ("markdown", "json"):
            with self.subTest(table_format=fmt):
                parser = WordParser(table_format=fmt)
                sections = await parser.parse(visible, "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_picture_sections(
                        "Before table",
                        [(_PNG_PIXEL_B64, "image/png")],
                        after="After table",
                    ),
                )
                sections = await parser.parse(deleted, "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("Before table\nAfter table"),
                )

    async def test_image_in_table_text_box_emitted_once(self) -> None:
        """An image in a nested text-box paragraph is emitted once."""
        docx_bytes = _make_docx_with_image_in_table_text_box()
        sections = await WordParser().parse(docx_bytes, "demo.docx")
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before table\n|  |\n| --- |\n",
                [(_PNG_PIXEL_B64, "image/png")],
                after="After table",
            ),
        )

    async def test_image_inside_table_cell_excluded_when_disabled(
        self,
    ) -> None:
        """``include_image=False`` keeps only text sections."""
        docx_bytes = _make_docx_with_image_in_table_cell()
        parser = WordParser(include_image=False)
        sections = await parser.parse(docx_bytes, "table.docx")

        self.assertEqual([s.content.type for s in sections], ["text"])
        self.assertIn(
            "see screenshot",
            "\n".join(s.content.text for s in sections),
        )

    async def test_image_excluded_when_disabled(self) -> None:
        """``include_image=False`` keeps only text sections."""
        docx_bytes = _make_docx_with_image()
        parser = WordParser(include_image=False)
        sections = await parser.parse(docx_bytes, "rich.docx")

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": "Text before image\nText after image",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "rich.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_string_input_treated_as_path(self) -> None:
        """``str`` is interpreted as a filesystem path to the DOCX."""
        import tempfile

        docx_bytes = _make_docx_simple(["Alpha"])
        with tempfile.NamedTemporaryFile(
            suffix=".docx",
            delete=False,
        ) as f:
            f.write(docx_bytes)
            path = f.name
        try:
            parser = WordParser(include_image=False)
            sections = await parser.parse(path, "demo.docx")
            self.assertEqual(len(sections), 1)
        finally:
            os.unlink(path)

    async def test_supported_extensions(self) -> None:
        """``.docx`` is the only extension."""
        self.assertEqual(WordParser.supported_extensions(), [".docx"])

    async def test_table_format_validation(self) -> None:
        """Unknown ``table_format`` raises :class:`ValueError`."""
        with self.assertRaises(ValueError):
            WordParser(table_format="csv")  # type: ignore[arg-type]


class WordParserInlineSeparatorTest(IsolatedAsyncioTestCase):
    """Regression coverage for inline character elements such as tabs and
    breaks in Word paragraphs and table cells."""

    async def test_positional_tabs_in_paragraph_and_cell(self) -> None:
        """Preserve visible positional tabs without reviving deleted ones."""
        from docx import Document
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        doc = Document()
        tab = (
            '<w:ptab w:alignment="right" w:relativeTo="margin" '
            'w:leader="none"/>'
        )
        for paragraph in (
            doc.add_paragraph(),
            doc.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0],
        ):
            paragraph._element.append(  # pylint: disable=protected-access
                parse_xml(
                    f'<w:r {nsdecls("w")}><w:t>Invoice</w:t>{tab}</w:r>',
                ),
            )
            paragraph._element.append(  # pylint: disable=protected-access
                parse_xml(
                    f'<w:del {nsdecls("w")} w:id="1" w:author="test">'
                    f"<w:r>{tab}</w:r></w:del>",
                ),
            )
            paragraph.add_run("2026")

        sections = await WordParser(
            include_image=False,
            separate_table=True,
            table_format="json",
        ).parse(_document_bytes(doc), "demo.docx")

        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                *_expected_word_sections("Invoice\t2026"),
                *_expected_word_sections(
                    "<system-info>A table loaded as a JSON "
                    "array:</system-info>\n" + json.dumps([["Invoice\t2026"]]),
                ),
            ],
        )

    async def test_table_cell_preserves_run_tab(self) -> None:
        """Keep ordinary and inserted tabs, excluding deleted tabs/settings."""
        from docx import Document
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        from docx.shared import Inches

        doc = Document()
        table = doc.add_table(rows=3, cols=1)
        paragraph = table.cell(0, 0).paragraphs[0]
        paragraph.paragraph_format.tab_stops.add_tab_stop(Inches(1))
        paragraph.add_run("Trial\tVoltage")
        for row, revision in enumerate(("ins", "del"), start=1):
            paragraph = table.cell(row, 0).paragraphs[0]
            paragraph.add_run("micro")
            paragraph._element.append(  # pylint: disable=protected-access
                parse_xml(
                    f'<w:{revision} {nsdecls("w")} '
                    'w:id="1" w:author="test">'
                    f"<w:r><w:tab/></w:r></w:{revision}>",
                ),
            )
            paragraph.add_run("scope")
        buffer = io.BytesIO()
        doc.save(buffer)

        expected = {
            "json": (
                "<system-info>A table loaded as a JSON array:</system-info>\n"
                + json.dumps(
                    [["Trial\tVoltage"], ["micro\tscope"], ["microscope"]],
                )
            ),
            "markdown": (
                "| Trial\tVoltage |\n| --- |\n"
                "| micro\tscope |\n| microscope |\n"
            ),
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=table_format,
                ).parse(buffer.getvalue(), "demo.docx")

                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(text),
                )

    async def test_inline_tabs_and_soft_breaks_are_preserved(self) -> None:
        """Tabs and consecutive soft breaks remain inside a paragraph."""
        from docx import Document as DocxDocument

        expected = "Name\tAlice\nDepartment\t\tEngineering\n\nEnd"
        docx_bytes = _make_docx_simple([expected])
        self.assertEqual(
            DocxDocument(io.BytesIO(docx_bytes)).paragraphs[0].text,
            expected,
        )

        sections = await WordParser(include_image=False).parse(
            docx_bytes,
            "inline.docx",
        )

        self.assertEqual([s.content.text for s in sections], [expected])

    async def test_inline_separators_across_runs_keep_order(self) -> None:
        """Separators in their own runs retain their position and count."""
        from docx import Document as DocxDocument

        doc = DocxDocument()
        paragraph = doc.add_paragraph()
        parts = ["First", "\t", "second", "\n\t", "third", "\n", "last"]
        for part in parts:
            paragraph.add_run(part)
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "runs.docx",
        )

        self.assertEqual(
            [s.content.text for s in sections],
            ["First\tsecond\n\tthird\nlast"],
        )

    async def test_inline_break_types(self) -> None:
        """Text wrapping and carriage returns differ from layout breaks."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        doc = DocxDocument()
        paragraph = doc.add_paragraph()
        run = parse_xml(
            f'<w:r {nsdecls("w")}>'
            "<w:t>One</w:t><w:cr/><w:t>Two</w:t>"
            '<w:br w:type="textWrapping"/><w:t>Three</w:t>'
            '<w:br w:type="page"/><w:t>Four</w:t>'
            '<w:br w:type="column"/><w:t>Five</w:t></w:r>',
        )
        paragraph._element.append(run)  # pylint: disable=protected-access
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "breaks.docx",
        )

        self.assertEqual(
            [s.content.text for s in sections],
            ["One\nTwo\nThreeFourFive"],
        )

    async def test_inline_separators_in_hyperlinks_and_revisions(self) -> None:
        """Nested runs keep both their text and their inline separators."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        doc = DocxDocument()
        paragraph = doc.add_paragraph("Before ")
        hyperlink = parse_xml(
            f'<w:hyperlink {nsdecls("w")} w:anchor="bookmark">'
            "<w:r><w:t>linked</w:t><w:tab/><w:t>label</w:t></w:r>"
            "</w:hyperlink>",
        )
        # pylint: disable-next=protected-access
        paragraph._element.append(hyperlink)
        paragraph.add_run(" ")
        revision = parse_xml(
            f'<w:ins {nsdecls("w")} w:id="1" w:author="test">'
            "<w:r><w:t>revised</w:t><w:br/><w:t>text</w:t></w:r></w:ins>",
        )
        paragraph._element.append(revision)  # pylint: disable=protected-access
        paragraph.add_run(" after")
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "nested-runs.docx",
        )

        self.assertEqual(
            [s.content.text for s in sections],
            ["Before linked\tlabel revised\ntext after"],
        )

    async def test_deleted_inline_separators_are_ignored(self) -> None:
        """Deleted separators are omitted while inserted ones are kept."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        for separator, expected in (("tab", "\t"), ("br", "\n"), ("cr", "\n")):
            with self.subTest(separator=separator):
                doc = DocxDocument()
                paragraph = doc.add_paragraph("Before")
                deleted = parse_xml(
                    f'<w:del {nsdecls("w")} w:id="1" w:author="test">'
                    "<w:r><w:delText>removed</w:delText>"
                    f"<w:{separator}/></w:r></w:del>",
                )
                # pylint: disable-next=protected-access
                paragraph._element.append(deleted)
                paragraph.add_run("After")
                inserted = parse_xml(
                    f'<w:ins {nsdecls("w")} w:id="2" w:author="test">'
                    f"<w:r><w:{separator}/><w:t>Inserted</w:t></w:r>"
                    "</w:ins>",
                )
                # pylint: disable-next=protected-access
                paragraph._element.append(inserted)
                buffer = io.BytesIO()
                doc.save(buffer)

                sections = await WordParser(include_image=False).parse(
                    buffer.getvalue(),
                    "demo.docx",
                )

                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(f"BeforeAfter{expected}Inserted"),
                )

    async def test_inline_separators_preserve_text_fallback(self) -> None:
        """Separators alone do not hide non-w:t text from the fallback."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        for separator in ("tab", "br"):
            with self.subTest(separator=separator):
                doc = DocxDocument()
                paragraph = doc.add_paragraph()
                run = parse_xml(
                    f'<w:r {nsdecls("w")}>'
                    f"<w:noBreakHyphen/><w:{separator}/></w:r>",
                )
                # pylint: disable-next=protected-access
                paragraph._element.append(run)
                buffer = io.BytesIO()
                doc.save(buffer)

                sections = await WordParser(include_image=False).parse(
                    buffer.getvalue(),
                    "fallback.docx",
                )

                self.assertEqual([s.content.text for s in sections], ["-"])

    async def test_nonbreaking_hyphen_in_table_cells_is_kept(self) -> None:
        """A ``w:noBreakHyphen`` in a cell survives both table formats."""
        from docx import Document as DocxDocument
        from docx.oxml import OxmlElement

        document = DocxDocument()
        table = document.add_table(rows=2, cols=1)
        table.cell(0, 0).text = "ISBN"
        paragraph = table.cell(1, 0).paragraphs[0]
        # pylint: disable-next=protected-access
        paragraph.add_run("ISBN")._r.append(
            OxmlElement("w:noBreakHyphen"),
        )
        paragraph.add_run("978")
        buffer = io.BytesIO()
        document.save(buffer)

        for table_format, expected_tail in (
            ("markdown", "| ISBN-978 |"),
            ("json", '[["ISBN"], ["ISBN-978"]]'),
        ):
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=table_format,
                ).parse(buffer.getvalue(), "demo.docx")
                self.assertEqual(len(sections), 1)
                self.assertIn(expected_tail, sections[0].content.text)

    async def test_table_nonbreaking_hyphens_respect_revisions(self) -> None:
        """Keep normal and inserted hyphens, but omit deleted ones."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        document = DocxDocument()
        table = document.add_table(rows=2, cols=1)
        table.cell(0, 0).text = "ISBN"
        paragraph = parse_xml(
            f'<w:p {nsdecls("w")}>'
            "<w:r><w:t>ISBN</w:t><w:noBreakHyphen/>"
            "<w:t>97</w:t></w:r>"
            '<w:del w:id="1" w:author="test">'
            "<w:r><w:noBreakHyphen/></w:r></w:del>"
            "<w:r><w:t>8</w:t></w:r>"
            '<w:ins w:id="2" w:author="test">'
            "<w:r><w:noBreakHyphen/><w:t>1</w:t></w:r></w:ins>"
            "</w:p>",
        )
        cell = table.cell(1, 0)
        # pylint: disable-next=protected-access
        cell._tc.replace(cell.paragraphs[0]._p, paragraph)
        buffer = io.BytesIO()
        document.save(buffer)

        for table_format, expected in (
            ("markdown", "| ISBN |\n| --- |\n| ISBN-978-1 |\n"),
            (
                "json",
                "<system-info>A table loaded as a JSON array:</system-info>"
                '\n[["ISBN"], ["ISBN-978-1"]]',
            ),
        ):
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=table_format,
                ).parse(buffer.getvalue(), "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(expected),
                )

    async def test_break_types_in_table_cells(self) -> None:
        """Page and column breaks do not insert text line breaks."""
        from docx import Document
        from docx.enum.text import WD_BREAK

        for kind, expected in (
            (WD_BREAK.PAGE, "beforeafter"),
            (WD_BREAK.COLUMN, "beforeafter"),
            (WD_BREAK.LINE, "before\nafter"),
        ):
            with self.subTest(kind=kind):
                document = Document()
                para = (
                    document.add_table(rows=1, cols=1).cell(0, 0).paragraphs[0]
                )
                para.add_run("before").add_break(kind)
                para.add_run("after")
                buf = io.BytesIO()
                document.save(buf)
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format="json",
                ).parse(buf.getvalue(), "sample.docx")
                payload = sections[0].content.text.split("\n", 1)[1]
                self.assertEqual(json.loads(payload), [[expected]])

    async def test_table_deleted_breaks_are_omitted(self) -> None:
        """Deleted breaks in a cell are omitted, like in paragraphs."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        for separator in ("br", "cr"):
            with self.subTest(separator=separator):
                document = DocxDocument()
                table = document.add_table(rows=1, cols=1)
                paragraph = parse_xml(
                    f'<w:p {nsdecls("w")}>'
                    "<w:r><w:t>kept</w:t></w:r>"
                    '<w:del w:id="1" w:author="test">'
                    f"<w:r><w:{separator}/></w:r></w:del>"
                    "<w:r><w:t>after</w:t></w:r>"
                    "</w:p>",
                )
                cell = table.cell(0, 0)
                # pylint: disable-next=protected-access
                cell._tc.replace(cell.paragraphs[0]._p, paragraph)
                buffer = io.BytesIO()
                document.save(buffer)

                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format="markdown",
                ).parse(buffer.getvalue(), "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("| keptafter |\n| --- |\n"),
                )

    async def test_table_deleted_text_is_omitted(self) -> None:
        """Tracked deletions in a cell are omitted, like in paragraphs."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls

        document = DocxDocument()
        table = document.add_table(rows=1, cols=1)
        paragraph = parse_xml(
            f'<w:p {nsdecls("w")}>'
            "<w:r><w:t>kept</w:t></w:r>"
            '<w:del w:id="1" w:author="test">'
            "<w:r><w:t>deleted-secret</w:t></w:r></w:del>"
            '<w:ins w:id="2" w:author="test">'
            "<w:r><w:t>inserted</w:t></w:r></w:ins>"
            "</w:p>",
        )
        cell = table.cell(0, 0)
        # pylint: disable-next=protected-access
        cell._tc.replace(cell.paragraphs[0]._p, paragraph)
        buffer = io.BytesIO()
        document.save(buffer)

        for table_format, expected in (
            ("markdown", "| keptinserted |\n| --- |\n"),
            (
                "json",
                "<system-info>A table loaded as a JSON array:</system-info>"
                '\n[["keptinserted"]]',
            ),
        ):
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=table_format,
                ).parse(buffer.getvalue(), "demo.docx")
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(expected),
                )


class WordParserParagraphTest(IsolatedAsyncioTestCase):
    """Regression coverage for paragraph and text-box extraction."""

    async def test_blank_paragraph_with_a_run_is_preserved(self) -> None:
        """A blank-looking paragraph whose only run holds a space or a line
        break is still a blank line."""
        from docx import Document as DocxDocument

        doc = DocxDocument()
        doc.add_paragraph("Paragraph one.")
        doc.add_paragraph(" ")  # a run that holds only a space
        break_only = doc.add_paragraph()  # a run that holds only <w:br/>
        break_only.add_run().add_break()
        doc.add_paragraph("Paragraph two.")
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )

        self.assertEqual(
            sections[0].content.text,
            "Paragraph one.\n\n\nParagraph two.",
        )

    async def test_paragraph_with_a_field_code_is_not_a_blank_line(
        self,
    ) -> None:
        """A paragraph holding field instructions is not a blank line, even
        though the extractor returns no text for it."""
        from docx import Document as DocxDocument
        from docx.oxml import OxmlElement

        doc = DocxDocument()
        doc.add_paragraph("Paragraph one.")
        field_run = doc.add_paragraph().add_run()
        instr = OxmlElement("w:instrText")
        instr.text = " PAGE "
        # pylint: disable-next=protected-access
        field_run._element.append(instr)
        doc.add_paragraph("Paragraph two.")
        buffer = io.BytesIO()
        doc.save(buffer)

        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )

        self.assertEqual(
            sections[0].content.text,
            "Paragraph one.\nParagraph two.",
        )

    async def test_text_boxes_are_separate_and_read_once(self) -> None:
        """Read modern text boxes once, with or without a VML fallback."""
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            payload = _make_docx_with_text_box(template, blank_after=True)
            expected = _expected_word_sections(
                "Paragraph text\nCallout\n\nAfter",
            )
            for include_image in (True, False):
                with self.subTest(shape=name, include_image=include_image):
                    parser = WordParser(include_image=include_image)
                    sections = await parser.parse(payload, "demo.docx")
                    self.assertEqual(
                        [section.model_dump() for section in sections],
                        expected,
                    )

    async def test_text_box_paragraph_boundaries_are_preserved(self) -> None:
        """Separate text-box paragraphs while joining runs within each."""
        paragraphs = (
            "<w:p><w:r><w:t>First </w:t></w:r>"
            "<w:r><w:t>paragraph</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p>"
        )
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
            (
                "fallback_only",
                _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
                    "<w:t>{inside}</w:t>",
                    "<w:t/>",
                    1,
                ),
            ),
        ):
            with self.subTest(shape=name):
                template = template.replace(
                    "<w:p><w:r><w:t>{inside}</w:t></w:r></w:p>",
                    paragraphs,
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(
                        "Paragraph text\nFirst paragraph\n"
                        "Second paragraph\nAfter",
                    ),
                )

    async def test_text_box_keeps_interior_blank_paragraphs(self) -> None:
        """Keep blank lines between visible paragraphs in the chosen box."""
        paragraphs = (
            "<w:p><w:r><w:t>First</w:t></w:r></w:p>"
            "<w:p/>"
            "<w:p><w:pPr/><w:r/></w:p>"
            "<w:p><w:r><w:t>Last</w:t></w:r></w:p>"
        )
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            (
                "fallback_only",
                _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
                    "<w:t>{inside}</w:t>",
                    "<w:t/>",
                    1,
                ),
            ),
        ):
            with self.subTest(shape=name):
                template = template.replace(
                    "<w:p><w:r><w:t>{inside}</w:t></w:r></w:p>",
                    paragraphs,
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(
                        "Paragraph text\nFirst\n\n\nLast\nAfter",
                    ),
                )

    async def test_text_box_blank_in_content_control(self) -> None:
        """A block control must not hide a blank text-box paragraph."""
        blank = "<w:p/>"
        for depth in range(3):
            with self.subTest(depth=depth):
                template = _DOCX_MODERN_TEXT_BOX.replace(
                    "<w:p><w:r><w:t>{inside}</w:t></w:r></w:p>",
                    "<w:p><w:r><w:t>First</w:t></w:r></w:p>"
                    f"{blank}"
                    "<w:p><w:r><w:t>Last</w:t></w:r></w:p>",
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(
                        "Paragraph text\nFirst\n\nLast\nAfter",
                    ),
                )
            blank = f"<w:sdt><w:sdtContent>{blank}</w:sdtContent></w:sdt>"

    async def test_text_box_paragraphs_keep_inline_separators(self) -> None:
        """Keep paragraph and inline boundaries with no surrounding text."""
        paragraphs = (
            "<w:p><w:r><w:t>A</w:t><w:tab/><w:t>B</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>C</w:t><w:br/><w:t>D</w:t>"
            "<w:cr/><w:t>E</w:t></w:r></w:p>"
        )
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(shape=name):
                template = template.replace(
                    "<w:p><w:r><w:t>{inside}</w:t></w:r></w:p>",
                    paragraphs,
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template, before=""),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("A\tB\nC\nD\nE\nAfter"),
                )

    async def test_inline_separators_with_text_box_branches(self) -> None:
        """Preserve inline separators while reading each text box once."""
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(shape=name):
                template = template.replace(
                    "<w:t>{before}</w:t>",
                    "<w:t>Before</w:t><w:tab/><w:t>text</w:t>",
                ).replace(
                    "<w:t>{inside}</w:t>",
                    "<w:t>Callout</w:t><w:tab/><w:t>value</w:t>"
                    "<w:br/><w:t>next</w:t>",
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections(
                        "Before\ttext\nCallout\tvalue\nnext\nAfter",
                    ),
                )

    async def test_separator_only_choice_keeps_readable_fallback(
        self,
    ) -> None:
        """Inline separators alone do not make a text-box branch readable."""
        for choice_xml in (
            "<w:tab/>",
            "<w:br/>",
            "<w:cr/>",
            "<w:tab/><w:br/><w:cr/>",
        ):
            with self.subTest(choice_xml=choice_xml):
                template = _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
                    "<w:t>{inside}</w:t>",
                    choice_xml,
                    1,
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("Paragraph text\nCallout\nAfter"),
                )

    async def test_separator_only_text_box_keeps_paragraph_fallback(
        self,
    ) -> None:
        """Text-box separators do not hide non-w:t paragraph characters."""
        for name, template in (
            ("modern", _DOCX_MODERN_TEXT_BOX),
            ("with_fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(shape=name):
                template = template.replace(
                    "<w:t>{before}</w:t>",
                    "<w:noBreakHyphen/><w:tab/>",
                ).replace(
                    "<w:t>{inside}</w:t>",
                    "<w:tab/><w:br/>",
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("-\nAfter"),
                )

    async def test_text_box_fallback_is_used_without_readable_choice(
        self,
    ) -> None:
        """Keep fallback text when Choice has no readable Word text."""
        for choice_xml in ("", "<w:t/>", "<w:t>   </w:t>"):
            with self.subTest(choice_xml=choice_xml):
                template = _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
                    "<w:t>{inside}</w:t>",
                    choice_xml,
                    1,
                )
                sections = await WordParser(include_image=False).parse(
                    _make_docx_with_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_sections("Paragraph text\nCallout\nAfter"),
                )

    async def test_distinct_text_boxes_with_identical_text_are_kept(
        self,
    ) -> None:
        """Deduplicate alternate representations, not equal text boxes."""
        sections = await WordParser(include_image=False).parse(
            _make_docx_with_text_box(
                _DOCX_TEXT_BOX_WITH_VML_FALLBACK,
                text_box_count=2,
            ),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("Paragraph text\nCallout\nCallout\nAfter"),
        )

    async def test_nonbreaking_hyphen_inside_text_is_kept(self) -> None:
        """A ``w:noBreakHyphen`` between text runs is not dropped."""
        from docx import Document as DocxDocument
        from docx.oxml import OxmlElement

        document = DocxDocument()
        paragraph = document.add_paragraph()
        # pylint: disable-next=protected-access
        paragraph.add_run("ISBN")._r.append(
            OxmlElement("w:noBreakHyphen"),
        )
        paragraph.add_run("978")
        buffer = io.BytesIO()
        document.save(buffer)
        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("ISBN-978"),
        )

    async def test_paragraph_with_only_nonbreaking_hyphens_is_kept(
        self,
    ) -> None:
        """The paragraph text fallback preserves non-w:t characters."""
        from docx import Document as DocxDocument
        from docx.oxml import OxmlElement

        document = DocxDocument()
        document.add_paragraph("Before")
        run = document.add_paragraph().add_run()
        for _ in range(3):
            # pylint: disable-next=protected-access
            run._r.append(OxmlElement("w:noBreakHyphen"))
        document.add_paragraph("After")
        buffer = io.BytesIO()
        document.save(buffer)
        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("Before\n---\nAfter"),
        )

    async def test_non_textbox_alternatives_are_unchanged(self) -> None:
        """Branch selection must not affect content outside text boxes."""
        from docx import Document as DocxDocument
        from docx.oxml import parse_xml

        document = DocxDocument()
        document.element.body.insert(
            0,
            parse_xml(
                f"<w:p {_DOCX_TEXT_BOX_NS}><w:r><mc:AlternateContent>"
                '<mc:Choice Requires="wps"><w:t>Choice</w:t></mc:Choice>'
                "<mc:Fallback><w:t>Fallback</w:t></mc:Fallback>"
                "</mc:AlternateContent></w:r></w:p>",
            ),
        )
        document.add_paragraph("After")
        buffer = io.BytesIO()
        document.save(buffer)
        sections = await WordParser(include_image=False).parse(
            buffer.getvalue(),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("ChoiceFallback\nAfter"),
        )


class WordParserPictureRevisionTest(IsolatedAsyncioTestCase):
    """Picture visibility when Word tracks changes."""

    async def test_removed_drawing_does_not_split_body_text(self) -> None:
        """A tracked-deleted inline picture is absent from sections."""
        from docx import Document
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn

        doc = Document()
        run = doc.add_paragraph("Before").add_run()
        run.add_picture(io.BytesIO(_PNG_PIXEL))
        deleted = OxmlElement("w:del")
        deleted.set(qn("w:id"), "1")
        deleted.set(qn("w:author"), "Reviewer")
        run_element = run._element  # pylint: disable=protected-access
        run_element.addprevious(deleted)
        deleted.append(run_element)
        doc.add_paragraph("After")

        sections = await WordParser().parse(_document_bytes(doc), "demo.docx")

        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("Before\nAfter"),
        )

        _delete_paragraph_mark(doc.paragraphs[0], 2)
        sections = await WordParser().parse(_document_bytes(doc), "demo.docx")
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections("BeforeAfter"),
        )

    async def test_table_pictures_respect_revision_ancestry(self) -> None:
        """Keep only the move-destination picture in a table paragraph."""
        from docx import Document
        from docx.oxml import parse_xml

        doc = Document()
        cell = doc.add_table(rows=1, cols=1).cell(0, 0)
        rel_id, _ = doc.part.get_or_add_image(io.BytesIO(_GIF_PIXEL))
        paragraph = cell.paragraphs[0]
        element = paragraph._p  # pylint: disable=protected-access
        moved_from = parse_xml(
            f'<w:moveFrom {_DOCX_PICTURE_NS} w:id="1" w:author="Reviewer"/>',
        )
        element.append(moved_from)
        source_run = paragraph.add_run()
        source_run.add_picture(io.BytesIO(_GIF_PIXEL))
        moved_from.append(source_run._r)  # pylint: disable=protected-access
        element.append(
            parse_xml(
                f'<w:del {_DOCX_PICTURE_NS} w:id="2" w:author="Reviewer">'
                "<w:r><w:pict><v:shape>"
                f'<v:imagedata r:id="{rel_id}"/>'
                "</v:shape></w:pict></w:r></w:del>",
            ),
        )
        run = paragraph.add_run()
        run.add_picture(io.BytesIO(_PNG_PIXEL))
        moved_to = parse_xml(
            f'<w:moveTo {_DOCX_PICTURE_NS} w:id="3" w:author="Reviewer"/>',
        )
        run_element = run._element  # pylint: disable=protected-access
        run_element.addprevious(moved_to)
        moved_to.append(run_element)

        sections = await WordParser().parse(_document_bytes(doc), "demo.docx")
        pictures = [
            section.content.source.data
            for section in sections
            if isinstance(section.content, DataBlock)
        ]

        self.assertEqual(pictures, [_PNG_PIXEL_B64])


class WordParserTextBoxPictureTest(IsolatedAsyncioTestCase):
    """Regression coverage for pictures inside Word text boxes."""

    async def test_picture_in_text_box_is_emitted_once(self) -> None:
        """A picture in a text box is read once, with or without the VML
        copy of the box that Word saves in ``mc:Fallback``."""
        for name, template in (
            ("drawing only", _DOCX_MODERN_TEXT_BOX),
            ("with VML fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(name):
                sections = await WordParser().parse(
                    _make_docx_with_text_box_pictures(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_picture_sections(
                        "Before\nFigure 1\nCaption",
                        [(_PNG_PIXEL_B64, "image/png")],
                    ),
                )

    async def test_picture_in_table_text_box_is_emitted_once(self) -> None:
        """A picture-only text box in a table cell is read once too."""
        for name, template in (
            ("drawing only", _DOCX_MODERN_TEXT_BOX),
            ("with VML fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(name):
                sections = await WordParser().parse(
                    _make_docx_with_text_box_pictures(
                        template,
                        in_table=True,
                        inside="",
                    ),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    _expected_word_picture_sections(
                        "Before\n| Figure 1 |\n| --- |\n",
                        [(_PNG_PIXEL_B64, "image/png")],
                    ),
                )

    async def test_each_picture_in_a_text_box_is_kept(self) -> None:
        """Different pictures, and a repeated one, each come out once per
        place, in order."""
        sections = await WordParser().parse(
            _make_docx_with_text_box_pictures(
                _DOCX_TEXT_BOX_WITH_VML_FALLBACK,
                (_PNG_PIXEL, _GIF_PIXEL, _PNG_PIXEL),
            ),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before\nFigure 1\nCaption",
                [
                    (_PNG_PIXEL_B64, "image/png"),
                    (_GIF_PIXEL_B64, "image/gif"),
                    (_PNG_PIXEL_B64, "image/png"),
                ],
            ),
        )

    async def test_vml_copy_of_a_picture_group_is_skipped(self) -> None:
        """A picture group's VML fallback does not repeat its picture."""
        sections = await WordParser().parse(
            _make_docx_with_alternate_picture(
                "wpg",
                '<w:drawing><wp:inline><wp:extent cx="9525" cy="9525"/>'
                '<wp:docPr id="300" name="Group 300"/><a:graphic>'
                "<a:graphicData uri="
                '"http://schemas.microsoft.com/office/word/2010/'
                'wordprocessingGroup"><wpg:wgp><pic:pic><pic:blipFill>'
                '<a:blip r:embed="{rid}"/></pic:blipFill></pic:pic>'
                "</wpg:wgp></a:graphicData></a:graphic></wp:inline>"
                "</w:drawing>",
                '<w:pict><v:group><v:shape><v:imagedata r:id="{rid}"/>'
                "</v:shape></v:group></w:pict>",
            ),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before\nFigure 1",
                [(_PNG_PIXEL_B64, "image/png")],
            ),
        )

    async def test_choice_picture_is_read_before_fallback(self) -> None:
        """When both branches hold a picture, only the choice's is read."""
        sections = await WordParser().parse(
            _make_docx_with_alternate_picture(
                "wps",
                '<w:drawing><wp:inline><wp:extent cx="9525" cy="9525"/>'
                '<wp:docPr id="302" name="Picture 302"/><a:graphic>'
                "<a:graphicData uri="
                '"http://schemas.openxmlformats.org/drawingml/2006/picture">'
                '<pic:pic><pic:blipFill><a:blip r:embed="{rid}"/>'
                "</pic:blipFill></pic:pic></a:graphicData></a:graphic>"
                "</wp:inline></w:drawing>",
                '<w:pict><v:shape><v:imagedata r:id="{gif_rid}"/>'
                "</v:shape></w:pict>",
            ),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before\nFigure 1",
                [(_PNG_PIXEL_B64, "image/png")],
            ),
        )

    async def test_fallback_picture_is_read_without_choice_picture(
        self,
    ) -> None:
        """A fallback picture is still read when no choice has one."""
        sections = await WordParser().parse(
            _make_docx_with_alternate_picture(
                "wps",
                '<w:drawing><wp:inline><wp:extent cx="9525" cy="9525"/>'
                '<wp:docPr id="301" name="Shape 301"/><a:graphic>'
                "<a:graphicData uri="
                '"http://schemas.microsoft.com/office/word/2010/'
                'wordprocessingShape"><wps:wsp/></a:graphicData>'
                "</a:graphic></wp:inline></w:drawing>",
                '<w:pict><v:shape><v:imagedata r:id="{rid}"/></v:shape>'
                "</w:pict>",
            ),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_picture_sections(
                "Before\nFigure 1",
                [(_PNG_PIXEL_B64, "image/png")],
            ),
        )


class WordTrackedMovesTest(IsolatedAsyncioTestCase):
    """Keep moved text once, at its destination, in the public parser."""

    async def test_paragraph_keeps_only_move_destination(self) -> None:
        """Omit source runs and their separators without losing neighbours."""
        from docx import Document

        document = Document()
        document.add_paragraph("Before")
        paragraph = document.add_paragraph()
        _append_tracked_move(
            paragraph._element,  # pylint: disable=protected-access
        )
        document.add_paragraph("After")

        sections = await WordParser(include_image=False).parse(
            _document_bytes(document),
            "moves.docx",
        )

        self.assertEqual(len(sections), 1)
        self.assertEqual(
            sections[0].content.text,
            "Before\nMoved sentence. Other sentence.\nAfter",
        )
        self.assertEqual(sections[0].source, "moves.docx")

    async def test_text_box_keeps_only_move_destination(self) -> None:
        """Apply the same revision handling to anchored text-box content."""
        from docx import Document
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls, qn

        document = Document()
        paragraph = document.add_paragraph("Outside")
        drawing = parse_xml(
            f'<w:r {nsdecls("w")} '
            'xmlns:v="urn:schemas-microsoft-com:vml">'
            "<w:pict><v:shape><v:textbox><w:txbxContent><w:p/>"
            "</w:txbxContent></v:textbox></v:shape></w:pict></w:r>",
        )
        text_box_paragraph = drawing.find(".//" + qn("w:p"))
        _append_tracked_move(text_box_paragraph)
        paragraph._element.append(drawing)  # pylint: disable=protected-access

        sections = await WordParser(include_image=False).parse(
            _document_bytes(document),
            "moves.docx",
        )

        self.assertEqual(len(sections), 1)
        self.assertEqual(
            sections[0].content.text,
            "Outside\nMoved sentence. Other sentence.",
        )

    async def test_table_keeps_only_move_destination(self) -> None:
        """Markdown and JSON must both omit the obsolete cell text."""
        from docx import Document

        document = Document()
        table = document.add_table(rows=2, cols=1)
        table.cell(0, 0).text = "Header"
        paragraph = table.cell(1, 0).paragraphs[0]
        _append_tracked_move(
            paragraph._element,  # pylint: disable=protected-access
        )
        expected = {
            "markdown": "| Header |\n| --- |\n"
            "| Moved sentence. Other sentence. |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Header"], '
            '["Moved sentence. Other sentence."]]',
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    include_image=False,
                    separate_table=True,
                    table_format=table_format,
                ).parse(_document_bytes(document), "moves.docx")

                self.assertEqual(len(sections), 1)
                self.assertEqual(sections[0].content.text, text)


class WordParserTableTextBoxTest(IsolatedAsyncioTestCase):
    """Regression coverage for text boxes anchored in table cells."""

    async def test_visible_box_preserves_cell_whitespace(self) -> None:
        """Keep original whitespace on either side of the box separator."""
        cell_text = "<w:t>{before}</w:t>"
        box_text = "<w:t>{inside}</w:t>"
        for cell_run, box_run, expected in (
            (f"<w:tab/>{cell_text}", box_text, "\tCell text\nCallout"),
            (f"{cell_text}<w:br/>", box_text, "Cell text\n\nCallout"),
            (
                cell_text,
                '<w:t xml:space="preserve"> {inside} </w:t>',
                "Cell text\n Callout ",
            ),
            ("<w:tab/>", box_text, "\t\nCallout"),
        ):
            with self.subTest(expected=expected):
                template = _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
                    cell_text,
                    cell_run,
                ).replace(box_text, box_run)
                sections = await WordParser(
                    separate_table=True,
                    table_format="json",
                ).parse(
                    _make_docx_with_table_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    json.loads(sections[0].content.text.split("\n", 1)[1]),
                    [["Note", expected]],
                )

    async def test_removed_text_box_preserves_cell_whitespace(self) -> None:
        """A removed box leaves the surrounding cell text untouched."""
        for revision in ("del", "moveFrom"):
            with self.subTest(revision=revision):
                template = (
                    _DOCX_MODERN_TEXT_BOX.replace(
                        "<w:t>{before}</w:t>",
                        "<w:tab/><w:t>{before}</w:t>",
                    )
                    .replace(
                        "<w:r><w:drawing>",
                        f'<w:{revision} w:id="1" w:author="Editor">'
                        "<w:r><w:drawing>",
                    )
                    .replace(
                        "</w:drawing></w:r>",
                        f"</w:drawing></w:r></w:{revision}>",
                    )
                )
                sections = await WordParser(
                    separate_table=True,
                    table_format="json",
                ).parse(
                    _make_docx_with_table_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    json.loads(sections[0].content.text.split("\n", 1)[1]),
                    [["Note", "\tCell text"]],
                )

    async def test_hyphen_only_choice_beats_empty_fallback(self) -> None:
        """A non-breaking hyphen makes a text-box choice readable."""
        template = _DOCX_TEXT_BOX_WITH_VML_FALLBACK.replace(
            "<w:t>{inside}</w:t>",
            "<w:noBreakHyphen/>",
            1,
        ).replace("<w:t>{inside}</w:t>", "<w:t/>")
        sections = await WordParser(separate_table=True).parse(
            _make_docx_with_table_text_box(template),
            "demo.docx",
        )
        self.assertEqual(
            [section.model_dump() for section in sections],
            [
                *_expected_word_sections(
                    "| Note | Cell text<br>- |\n| --- | --- |\n",
                ),
                *_expected_word_sections("After"),
            ],
        )

    async def test_text_box_in_table_cell_is_read_once(self) -> None:
        """A cell reads a text box once, on its own line, like a body
        paragraph, with or without the VML copy in ``mc:Fallback``."""
        for name, template in (
            ("drawing only", _DOCX_MODERN_TEXT_BOX),
            ("with VML fallback", _DOCX_TEXT_BOX_WITH_VML_FALLBACK),
        ):
            with self.subTest(name):
                sections = await WordParser(separate_table=True).parse(
                    _make_docx_with_table_text_box(template),
                    "demo.docx",
                )
                self.assertEqual(
                    [section.model_dump() for section in sections],
                    [
                        *_expected_word_sections(
                            "| Note | Cell text<br>Callout |\n"
                            "| --- | --- |\n",
                        ),
                        *_expected_word_sections("After"),
                    ],
                )

    async def test_table_cell_text_box_keeps_other_paragraphs(
        self,
    ) -> None:
        """The cell's other paragraphs keep their place after the box."""
        sections = await WordParser(
            separate_table=True,
            table_format="json",
        ).parse(
            _make_docx_with_table_text_box(
                _DOCX_TEXT_BOX_WITH_VML_FALLBACK,
                more_text="More text",
            ),
            "demo.docx",
        )
        self.assertEqual(
            json.loads(sections[0].content.text.split("\n", 1)[1]),
            [["Note", "Cell text\nCallout\nMore text"]],
        )
        self.assertEqual(sections[1].content.text, "After")


class WordParserContentControlTest(IsolatedAsyncioTestCase):
    """Regression coverage for block-level Word content controls."""

    async def test_block_content_control_text_is_kept(self) -> None:
        """A block-level ``w:sdt`` does not hide what it contains."""
        sections = await WordParser(include_image=False).parse(
            _make_docx_content_control(wrapped=True),
            "toc.docx",
        )

        self.assertEqual(
            [s.model_dump() for s in sections],
            [
                {
                    "content": {
                        "type": "text",
                        "text": (
                            "Before.\n"
                            "Controlled heading\n"
                            "| cell-a | cell-b |\n"
                            "| --- | --- |\n"
                            "\n"
                            "Nested control\n"
                            "After."
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    "source": "toc.docx",
                    "metadata": {},
                },
            ],
        )

    async def test_table_content_controls_are_transparent(self) -> None:
        """Rows, cells and cell paragraphs inside ``w:sdt`` are kept."""
        parser = WordParser(include_image=False)
        expected = (
            "| Name | Role |\n"
            "| --- | --- |\n"
            "| Alice | Engineer |\n"
            "| Bob | Manager |\n"
        )
        for wrapped in (None, "row", "cell", "paragraph"):
            with self.subTest(wrapped=wrapped):
                sections = await parser.parse(
                    _make_docx_table_content_control(wrapped),
                    "form.docx",
                )
                self.assertEqual(
                    [s.content.text for s in sections],
                    [expected],
                )

    async def test_content_control_is_transparent(self) -> None:
        """The same content parses the same wrapped or unwrapped."""
        parser = WordParser(include_image=False)
        wrapped = await parser.parse(
            _make_docx_content_control(wrapped=True),
            "d.docx",
        )
        plain = await parser.parse(
            _make_docx_content_control(wrapped=False),
            "d.docx",
        )

        self.assertEqual(
            [(s.content.text, s.source, s.metadata) for s in wrapped],
            [(s.content.text, s.source, s.metadata) for s in plain],
        )


class WordParserEquationTest(IsolatedAsyncioTestCase):
    """Read Word equations (OMML) as text instead of dropping them."""

    async def test_inline_and_display_equations(self) -> None:
        """Inline equations stay in their sentence; a display one is a line."""
        data = _make_docx_with_equations(
            _EQUATION_SENTENCE,
            _EQUATION_V,
            _word_run("After"),
        )

        sections = await WordParser().parse(data, "demo.docx")

        self.assertEqual(
            [section.model_dump() for section in sections],
            _expected_word_sections(
                "The energy is E=mc^2, where c is the speed of light.\n"
                "v=d/t\nAfter",
            ),
        )

    async def test_table_cell_equations(self) -> None:
        """Markdown and JSON tables keep equations in their cells."""
        from docx import Document
        from docx.oxml import parse_xml

        document = Document()
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Quantity"
        table.cell(0, 1).text = "Formula"
        table.cell(1, 0).text = "Speed"
        cell = table.cell(1, 1)._tc  # pylint: disable=protected-access
        cell.remove(cell.p_lst[0])
        cell.append(parse_xml(f"<w:p {_WORD_MATH_NS}>{_EQUATION_V}</w:p>"))
        expected = {
            "markdown": "| Quantity | Formula |\n| --- | --- |\n"
            "| Speed | v=d/t |\n",
            "json": "<system-info>A table loaded as a JSON array:"
            '</system-info>\n[["Quantity", "Formula"], ["Speed", "v=d/t"]]',
        }
        for table_format, text in expected.items():
            with self.subTest(table_format=table_format):
                sections = await WordParser(
                    separate_table=True,
                    table_format=table_format,
                ).parse(_document_bytes(document), "demo.docx")

                self.assertEqual(
                    [section.content.text for section in sections],
                    [text],
                )

    async def test_deleted_equation_is_skipped(self) -> None:
        """A tracked deletion removes a whole equation, as it removes text."""
        from docx import Document
        from docx.oxml import parse_xml

        content = (
            f"{_word_run('Speed ')}<w:del w:id='1' w:author='A'>"
            f"{_EQUATION_C}</w:del>{_word_run('unknown')}"
        )
        document = Document()
        document.add_paragraph("Before")
        document.element.body[-1].addprevious(
            parse_xml(f"<w:p {_WORD_MATH_NS}>{content}</w:p>"),
        )
        table = document.add_table(rows=1, cols=1)
        cell = table.cell(0, 0)._tc  # pylint: disable=protected-access
        cell.remove(cell.p_lst[0])
        cell.append(parse_xml(f"<w:p {_WORD_MATH_NS}>{content}</w:p>"))

        sections = await WordParser(include_image=False).parse(
            _document_bytes(document),
            "demo.docx",
        )

        self.assertEqual(
            [section.content.text for section in sections],
            ["Before\nSpeed unknown\n| Speed unknown |\n| --- |\n"],
        )

    async def test_text_box_equation_without_text_fallback(self) -> None:
        """A text box holding only an equation is read from its choice.

        The equation counts as readable text, so a fallback without it
        is not chosen instead.
        """
        text_box = (
            f"<w:r {_DOCX_TEXT_BOX_NS}><mc:AlternateContent>"
            '<mc:Choice Requires="wps"><w:drawing>'
            '<wp:inline distT="0" distB="0" distL="0" distR="0">'
            '<wp:extent cx="2743200" cy="914400"/>'
            '<wp:docPr id="1" name="Text Box 1"/>'
            "<a:graphic><a:graphicData uri="
            '"http://schemas.microsoft.com/office/word/2010/'
            'wordprocessingShape">'
            f"<wps:wsp><wps:txbx><w:txbxContent><w:p>{_EQUATION_C}</w:p>"
            "</w:txbxContent></wps:txbx></wps:wsp>"
            "</a:graphicData></a:graphic></wp:inline></w:drawing>"
            "</mc:Choice><mc:Fallback><w:pict/></mc:Fallback>"
            "</mc:AlternateContent></w:r>"
        )
        data = _make_docx_with_equations(_word_run("Outside") + text_box)

        sections = await WordParser(include_image=False).parse(
            data,
            "demo.docx",
        )

        self.assertEqual(
            [section.content.text for section in sections],
            ["Outside\nc"],
        )

    def test_equation_structures(self) -> None:
        """Structures Word draws instead of storing are written out."""
        from docx.oxml import parse_xml

        from agentscope.rag._parser._word import _math_text

        cases = {
            "sum": (
                "<m:nary><m:naryPr><m:chr m:val='∑'/></m:naryPr>"
                f"<m:sub>{_math_run('i=1')}</m:sub>"
                f"<m:sup>{_math_run('n')}</m:sup><m:e><m:sSub>"
                f"<m:e>{_math_run('x')}</m:e><m:sub>{_math_run('i')}"
                "</m:sub></m:sSub></m:e></m:nary>",
                "∑_(i=1)^n x_i",
            ),
            "integral without limits": (
                "<m:nary><m:naryPr><m:subHide m:val='1'/>"
                "<m:supHide m:val='1'/></m:naryPr><m:sub/><m:sup/>"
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
            "bracketed numerator": (
                f"<m:f><m:num><m:d><m:e>{_math_run('a+b')}</m:e></m:d>"
                f"</m:num><m:den>{_math_run('c')}</m:den></m:f>",
                "(a+b)/c",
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
            "function": (
                f"<m:func><m:fName>{_math_run('sin')}</m:fName>"
                f"<m:e>{_math_run('θ')}</m:e></m:func>",
                "sin θ",
            ),
            "absolute value": (
                "<m:d><m:dPr><m:begChr m:val='|'/><m:endChr m:val='|'/>"
                f"</m:dPr><m:e>{_math_run('x')}</m:e></m:d>",
                "|x|",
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
            "cube root": (
                f"<m:rad><m:deg>{_math_run('3')}</m:deg>"
                f"<m:e>{_math_run('x')}</m:e></m:rad>",
                "∛x",
            ),
            "fifth root": (
                f"<m:rad><m:deg>{_math_run('5')}</m:deg>"
                f"<m:e>{_math_run('x+1')}</m:e></m:rad>",
                "√(5&x+1)",
            ),
            "accent": (
                "<m:acc><m:accPr><m:chr m:val='\u0305'/></m:accPr>"
                f"<m:e>{_math_run('x')}</m:e></m:acc>",
                "x\u0305",
            ),
            "equation array": (
                f"<m:eqArr><m:e>{_math_run('x+y=1')}</m:e>"
                f"<m:e>{_math_run('x−y=0')}</m:e></m:eqArr>",
                "x+y=1\nx−y=0",
            ),
            "tracked changes": (
                f"{_math_run('a+')}<w:del w:id='1' w:author='A'>"
                f"{_math_run('b')}</w:del><w:ins w:id='2' w:author='A'>"
                f"{_math_run('c')}</w:ins>",
                "a+c",
            ),
        }
        for name, (markup, expected) in cases.items():
            with self.subTest(name=name):
                equation = parse_xml(
                    f"<m:oMath {_WORD_MATH_NS}>{markup}</m:oMath>",
                )
                self.assertEqual(_math_text(equation), expected)

        with self.subTest(name="display equation with two equations"):
            display = parse_xml(
                f"<m:oMathPara {_WORD_MATH_NS}>"
                f"<m:oMath>{_math_run('a=1')}</m:oMath>"
                f"<m:oMath>{_math_run('b=2')}</m:oMath></m:oMathPara>",
            )
            self.assertEqual(_math_text(display), "a=1\nb=2")
