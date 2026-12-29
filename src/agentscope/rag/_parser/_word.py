# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Word (.docx) file parser.

Walks the document element-by-element and emits one :class:`Section`
per contiguous content block — adjacent paragraphs (and, by default,
tables) are merged into a single text section; embedded images are
emitted as their own :class:`DataBlock` sections.

Supported options: ``include_image``, ``separate_table``,
``table_format``.  Chunking is **not** done here — long text stays
intact inside a section and is split downstream by a
:class:`~agentscope.rag.ChunkerBase`.
"""
from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from typing import Any, Literal, TYPE_CHECKING

from ..._logging import logger
from ...message import Base64Source, DataBlock, TextBlock
from .._document import Section
from ._base import ParserBase
from ._utils import (
    _guess_image_media_type,
    _table_to_json,
    _table_to_markdown,
)

if TYPE_CHECKING:
    from docx.document import Document as WordDocument
    from docx.table import Table as DocxTable
    from docx.text.paragraph import Paragraph as DocxParagraph

_VML_NS = "{urn:schemas-microsoft-com:vml}"
_MATH_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_RANGE_MARKERS = {
    _W_NS + "bookmarkStart",
    _W_NS + "bookmarkEnd",
    _W_NS + "commentRangeStart",
    _W_NS + "commentRangeEnd",
}
_ROW_TAG = _W_NS + "tr"
_ROW_DELETION = _W_NS + "trPr/" + _W_NS + "del"
_CELL_TAG = _W_NS + "tc"
_CELL_DELETION = _W_NS + "tcPr/" + _W_NS + "cellDel"
# Text boxes are read by their outer paragraph. Row and cell deletions
# live in properties, so their paragraphs have no enclosing w:del.
_TABLE_PARAGRAPHS = (
    ".//w:p[not(ancestor::w:p or ancestor::w:tr[w:trPr/w:del]"
    " or ancestor::w:tc[w:tcPr/w:cellDel])]"
)
_MC_ALTERNATE_CONTENT = (
    "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
    "AlternateContent"
)
# An equation is an ``m:oMath``; a display equation wraps its equations in
# an ``m:oMathPara``.
_MATH_TAGS = frozenset((_MATH_NS + "oMath", _MATH_NS + "oMathPara"))
_MATH_BRACKETS = {"(": ")", "[": "]", "{": "}"}


def _math_group(text: str) -> str:
    """Parenthesize a fraction, script or limit operand of several symbols.

    A single symbol, a number, and an operand that is already one bracketed
    group are left as they are.
    """
    if len(text) <= 1 or text.replace(".", "", 1).isdigit():
        return text
    closing = _MATH_BRACKETS.get(text[0])
    if closing is not None and text[-1] == closing:
        depth = 0
        for index, char in enumerate(text):
            if char == text[0]:
                depth += 1
            elif char == closing:
                depth -= 1
                if depth == 0:
                    if index == len(text) - 1:
                        return text
                    break
    return f"({text})"


def _math_text(element: Any) -> str:
    """Render a Word equation (OMML) as plain text.

    The equation's characters are kept in reading order, and the structures
    that plain characters cannot show are written out: ``^`` before a
    superscript, ``_`` before a subscript or a lower limit, ``/`` between
    the numerator and denominator of a fraction (``¦`` for a stack without
    a bar), ``√``, ``∛`` or ``∜`` before a radicand, and the delimiters and
    n-ary operators Word draws instead of storing as text. Operands of
    several symbols are parenthesized. ``E=mc^2``, ``v=d/t`` and
    ``∑_(i=1)^n x_i`` are examples. Each equation of a display equation,
    and each row of an equation array, is on its own line. Tracked
    deletions and moved-away text are skipped.

    Args:
        element (`Any`):
            An ``m:oMathPara`` or ``m:oMath`` element, or any element inside
            one.

    Returns:
        `str`:
            The equation as plain text.
    """
    from docx.oxml.ns import qn

    removed_tags = {qn("w:del"), qn("w:moveFrom")}
    text_tags = {_MATH_NS + "t", qn("w:t")}

    def tag(name: str) -> str:
        return _MATH_NS + name

    def part(node: Any, name: str) -> str:
        child = node.find(tag(name))
        return render(child) if child is not None else ""

    def prop(node: Any, properties: str, name: str, default: str) -> str:
        child = node.find(f"{tag(properties)}/{tag(name)}")
        if child is None:
            return default
        return child.get(tag("val"), default)

    def scripts(node: Any) -> str:
        sub, sup = part(node, "sub"), part(node, "sup")
        return (f"_{_math_group(sub)}" if sub else "") + (
            f"^{_math_group(sup)}" if sup else ""
        )

    # One return per structure.
    # pylint: disable-next=too-many-return-statements
    def render(node: Any) -> str:
        name = node.tag
        if name in removed_tags:
            return ""
        if name in text_tags:
            return node.text or ""
        if name == tag("oMathPara"):
            return "\n".join(
                render(child) for child in node.iterchildren(tag("oMath"))
            )
        if name == tag("f"):
            # A fraction without a bar is a stack, as in a binomial.
            stacked = prop(node, "fPr", "type", "bar") == "noBar"
            divider = "¦" if stacked else "/"
            numerator = _math_group(part(node, "num"))
            return f"{numerator}{divider}{_math_group(part(node, 'den'))}"
        if name in (tag("sSup"), tag("sSub"), tag("sSubSup")):
            return part(node, "e") + scripts(node)
        if name == tag("sPre"):
            return scripts(node) + part(node, "e")
        if name == tag("limLow"):
            return f"{part(node, 'e')}_{_math_group(part(node, 'lim'))}"
        if name == tag("limUpp"):
            return f"{part(node, 'e')}^{_math_group(part(node, 'lim'))}"
        if name == tag("nary"):
            operator = prop(node, "naryPr", "chr", "∫") + scripts(node)
            return f"{operator} {part(node, 'e')}"
        if name == tag("rad"):
            degree = part(node, "deg")
            radicand = _math_group(part(node, "e"))
            root = {"": "√", "3": "∛", "4": "∜"}.get(degree)
            if root is None:
                return f"√({degree}&{part(node, 'e')})"
            return root + radicand
        if name == tag("d"):
            separator = prop(node, "dPr", "sepChr", "|")
            items = separator.join(
                render(child) for child in node.iterchildren(tag("e"))
            )
            return (
                prop(node, "dPr", "begChr", "(")
                + items
                + prop(node, "dPr", "endChr", ")")
            )
        if name == tag("func"):
            argument = part(node, "e")
            if not argument.startswith(tuple(_MATH_BRACKETS)):
                argument = f" {argument}"
            return part(node, "fName") + argument
        if name == tag("acc"):
            return part(node, "e") + prop(node, "accPr", "chr", "\u0302")
        if name == tag("eqArr"):
            return "\n".join(
                render(child) for child in node.iterchildren(tag("e"))
            )
        if name == tag("m"):
            return "; ".join(
                ", ".join(render(cell) for cell in row.iterchildren(tag("e")))
                for row in node.iterchildren(tag("mr"))
            )
        return "".join(render(child) for child in node)

    return render(element)


def _is_deleted_table_element(element: Any) -> bool:
    """Skip tracked-deleted rows and cells before reading their contents."""
    if element.tag == _CELL_TAG:
        return element.find(_CELL_DELETION) is not None
    return element.tag == _ROW_TAG and element.find(_ROW_DELETION) is not None


def _extract_text_from_paragraph(
    para: DocxParagraph,
    *,
    preserve_whitespace: bool = False,
) -> str:
    """Extract text from a paragraph, including any text box anchored to it.

    The paragraph's own runs come first, then each text box once, as its own
    line. Reading every ``w:t`` under the paragraph in one pass would splice a
    text box into the middle of the surrounding sentence, and would read the
    ``mc:Fallback`` copy of a text box as a second occurrence of the same text.
    Each ``mc:AlternateContent`` containing a text box uses the first branch
    with readable Word text, retaining the fallback when its choices cannot
    supply any text. Every ``w:tab``, ``w:ptab``, ``w:cr``, ``w:br`` and
    ``w:noBreakHyphen`` run child is preserved as its rendered character in
    both the paragraph and its text boxes, and each equation as the plain
    text ``_math_text`` writes. Paragraph boundaries and interior blank
    paragraphs within each text box are retained.

    Args:
        para (`DocxParagraph`):
            The python-docx paragraph to read.
        preserve_whitespace (`bool`):
            Keep leading and trailing whitespace in table cell text and
            its text boxes, including blocks made up only of whitespace.

    Returns:
        `str`:
            The paragraph's text, with each text box on its own line.
    """
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    text_tag = qn("w:t")
    paragraph_tag = qn("w:p")
    text_box_tag = qn("w:txbxContent")
    removed_tags = {qn("w:del"), qn("w:moveFrom")}
    run_tag = qn("w:r")
    tab_tags = {qn("w:tab"), qn("w:ptab")}
    carriage_return_tag = qn("w:cr")
    no_break_hyphen_tag = qn("w:noBreakHyphen")
    separator_tags = {*tab_tags, carriage_return_tag, qn("w:br")}
    root = para._element

    def iter_text(element: Any) -> Iterator[Any]:
        """Visit text, inline separators and blank text-box paragraphs."""
        if element.tag in removed_tags:
            # Deleted and moved-away runs do not belong to the current text.
            return
        if _is_deleted_table_element(element):
            return
        if (
            element.tag in (text_tag, no_break_hyphen_tag)
            or element.tag in _MATH_TAGS
            or (
                element.tag in separator_tags
                and element.getparent().tag == run_tag
            )
        ):
            # An equation is read as a whole, by ``_math_text``.
            yield element
        elif (
            element.tag == _MC_ALTERNATE_CONTENT
            and element.find(".//" + text_box_tag) is not None
        ):
            texts: list[Any] = []
            for branch in element:
                texts = list(iter_text(branch))
                # Separators alone must not hide a readable fallback.
                if any(
                    text.tag == no_break_hyphen_tag
                    or (text.tag == text_tag and (text.text or "").strip())
                    or (text.tag in _MATH_TAGS and _math_text(text).strip())
                    for text in texts
                ):
                    break
            yield from texts
        elif element.tag == text_box_tag:
            for block in _body_elements(element):
                if block.tag == paragraph_tag and _is_blank_paragraph(
                    Paragraph(block, para),
                ):
                    yield block
                yield from iter_text(block)
        else:
            for child in element:
                yield from iter_text(child)

    own_parts: list[str] = []
    text_boxes: dict[Any, dict[Any, list[str]]] = {}
    for element in iter_text(root):
        if element.tag == paragraph_tag:
            # A blank before any visible content does not start a block.
            box = next(element.iterancestors(text_box_tag))
            paragraphs = text_boxes.get(box)
            if paragraphs is not None:
                paragraphs.setdefault(element, [])
            continue
        if element.tag == text_tag:
            value = element.text or ""
        elif element.tag in _MATH_TAGS:
            value = _math_text(element)
        elif element.tag == no_break_hyphen_tag:
            # Word renders the non-breaking hyphen as "-", as does
            # python-docx's ``Paragraph.text``.
            value = "-"
        elif element.tag in tab_tags:
            value = "\t"
        elif element.tag == carriage_return_tag:
            value = "\n"
        elif element.get(qn("w:type"), "textWrapping") == "textWrapping":
            value = "\n"
        else:
            # Page and column breaks do not contribute text.
            value = ""
        if not value:
            continue
        parts = own_parts
        paragraph = root
        for ancestor in element.iterancestors():
            if ancestor is root:
                break
            if ancestor.tag == paragraph_tag:
                paragraph = ancestor
            if ancestor.tag == text_box_tag:
                parts = text_boxes.setdefault(ancestor, {}).setdefault(
                    paragraph,
                    [],
                )
                break
        parts.append(value)

    blocks = ["".join(own_parts)]
    for paragraphs in text_boxes.values():
        while not paragraphs[next(reversed(paragraphs))]:
            paragraphs.popitem()
        blocks.append(
            "\n".join("".join(parts) for parts in paragraphs.values()),
        )
    if not preserve_whitespace:
        blocks = [block.strip() for block in blocks]
        if not any(blocks):
            # Separator-only extraction must not hide other non-w:t content.
            return para.text.strip()
    return "\n".join(block for block in blocks if block)


def _is_blank_paragraph(para: DocxParagraph) -> bool:
    """Return whether Word renders *para* as a blank line.

    A blank line has no text and no picture. It may still hold a run:
    typing a space before Enter leaves ``<w:t> </w:t>``, and Shift+Enter
    on an empty line leaves a run holding only ``<w:br/>``. A run that
    carries anything else (field instructions, a symbol, an equation) is
    not blank even when the extractor finds no text in it.
    """
    from docx.oxml.ns import qn

    root = para._element
    # A deleted paragraph mark joins this paragraph to the next one.
    if root.xpath("./w:pPr/w:rPr/w:del"):
        return False
    for tag in ("w:drawing", "w:pict", "w:object"):
        if root.findall(".//" + qn(tag)):
            return False
    if root.findall(".//" + _MATH_NS + "oMath"):
        return False

    blank_run_tags = {
        qn(tag)
        for tag in (
            "w:rPr",
            "w:br",
            "w:cr",
            "w:tab",
            "w:ptab",
            "w:lastRenderedPageBreak",
            "w:softHyphen",
        )
    }
    text_tag = qn("w:t")
    removed_tags = {qn("w:del"), qn("w:moveFrom")}
    for run in root.findall(".//" + qn("w:r")):
        if any(
            ancestor.tag in removed_tags for ancestor in run.iterancestors()
        ):
            # Runs inside a tracked deletion / move-away are not part of
            # the rendered paragraph, same as in the text extractor.
            continue
        for child in run:
            if child.tag == text_tag:
                if (child.text or "").strip():
                    return False
            elif child.tag not in blank_run_tags:
                return False
    return True


def _extract_table_data(table: DocxTable) -> list[list[str]]:
    """Extract table data from a python-docx Table, preserving line breaks,
    run-level tabs and equations within cells. Blank paragraphs between
    text paragraphs in the same cell are preserved.

    Horizontal merges (``w:gridSpan``) are expanded with empty strings so
    that every row has the same number of columns. Omitted leading and
    trailing cells (``w:gridBefore`` / ``w:gridAfter``) are also padded to
    preserve their grid positions. A row whose deletion was tracked in
    Word (``<w:del>`` directly under ``<w:trPr>``) is omitted: Word does
    not show it, and its cell XML is only a record of the removed
    content. Likewise, cells marked with ``w:tcPr/w:cellDel`` are
    skipped, retaining grid positions used by other cells. Vertically merged
    continuation cells (``w:vMerge`` without ``val="restart"``) are kept
    as-is — their XML content is typically empty, which is the desired
    behaviour for downstream renderers.

    A cell paragraph that anchors a visible text box keeps its own text
    first, then each box once on a separate line. Leading and trailing
    whitespace in each block is preserved.
    """
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph

    text_tag = qn("w:t")
    tab_tags = {qn("w:tab"), qn("w:ptab")}
    run_tag = qn("w:r")
    no_break_hyphen_tag = qn("w:noBreakHyphen")
    deleted_tag = qn("w:del")
    break_tags = {qn("w:br"), qn("w:cr")}
    move_source_tag = qn("w:moveFrom")
    table_tag = qn("w:tbl")
    cell_blocks = f"{_TABLE_PARAGRAPHS} | .//w:tbl[not(ancestor::w:p)]"
    grid_span_path = f"{qn('w:tcPr')}/{qn('w:gridSpan')}"
    table_data: list[list[str]] = []
    deleted_slots: set[int] = set()
    live_starts: set[int] = set()
    # Content controls (``w:sdt``) can wrap whole rows and cells; read
    # through them as ``_body_elements`` does for the document body.
    for tr in _body_elements(table._element):
        if tr.tag != _ROW_TAG or _is_deleted_table_element(tr):
            continue
        row_data: list[str] = []
        grid_before = tr.find(f"{qn('w:trPr')}/{qn('w:gridBefore')}")
        if grid_before is not None:
            row_data.extend([""] * int(grid_before.get(qn("w:val"), "0")))
        for tc in _body_elements(tr):
            if tc.tag != _CELL_TAG:
                continue
            grid_span = tc.find(grid_span_path)
            span = 1
            if grid_span is not None:
                span = int(
                    grid_span.get(qn("w:val"), grid_span.get("val", "1")),
                )
            start = len(row_data)
            if _is_deleted_table_element(tc):
                # Keep subsequent cells at their original grid positions.
                deleted_slots.update(range(start, start + span))
                row_data.extend([""] * span)
                continue
            live_starts.add(start)
            paragraphs: list[str] = []
            last_text_cell = None
            pending_blanks = 0
            for p_elem in tc.xpath(cell_blocks):
                # A nested table can have no visible rows or paragraphs.
                if p_elem.tag == table_tag:
                    last_text_cell = None
                    pending_blanks = 0
                    continue
                # Do not carry blank lines across nested cell boundaries.
                cell = next(p_elem.iterancestors(_CELL_TAG))
                if cell is not last_text_cell:
                    last_text_cell = None
                    pending_blanks = 0
                if p_elem.xpath(
                    ".//w:txbxContent[not(ancestor::w:del"
                    " or ancestor::w:moveFrom)]",
                ):
                    # Reading every w:t here would splice the text box
                    # into the sentence and read its mc:Fallback copy too.
                    para_text = _extract_text_from_paragraph(
                        Paragraph(p_elem, table),
                        preserve_whitespace=True,
                    )
                    if para_text:
                        if pending_blanks:
                            paragraphs.extend([""] * pending_blanks)
                            pending_blanks = 0
                        last_text_cell = cell
                        paragraphs.append(para_text)
                    continue
                text_parts: list[str] = []
                for element in p_elem.iter():
                    if any(
                        ancestor.tag == move_source_tag
                        or ancestor.tag in _MATH_TAGS
                        for ancestor in element.iterancestors()
                    ):
                        # An equation is read as a whole, below.
                        continue
                    if element.tag in _MATH_TAGS:
                        if not any(
                            ancestor.tag == deleted_tag
                            for ancestor in element.iterancestors()
                        ):
                            text_parts.append(_math_text(element))
                    elif (
                        element.tag == text_tag
                        and element.text
                        and not any(
                            ancestor.tag == deleted_tag
                            for ancestor in element.iterancestors()
                        )
                    ):
                        text_parts.append(element.text)
                    elif (
                        element.tag in tab_tags
                        and element.getparent().tag == run_tag
                        and not any(
                            ancestor.tag == deleted_tag
                            for ancestor in element.iterancestors()
                        )
                    ):
                        text_parts.append("\t")
                    elif element.tag == no_break_hyphen_tag:
                        if not any(
                            ancestor.tag == deleted_tag
                            for ancestor in element.iterancestors()
                        ):
                            text_parts.append("-")
                    elif element.tag in break_tags and (
                        element.tag == qn("w:cr")
                        or element.get(qn("w:type"), "textWrapping")
                        == "textWrapping"
                    ):
                        if not any(
                            ancestor.tag == deleted_tag
                            for ancestor in element.iterancestors()
                        ):
                            text_parts.append("\n")
                para_text = "".join(text_parts)
                if para_text:
                    if pending_blanks:
                        paragraphs.extend([""] * pending_blanks)
                        pending_blanks = 0
                    last_text_cell = cell
                    paragraphs.append(para_text)
                elif cell is last_text_cell and _is_blank_paragraph(
                    Paragraph(p_elem, table),
                ):
                    pending_blanks += 1
            row_data.append("\n".join(paragraphs))
            row_data.extend([""] * (span - 1))

        grid_after = tr.find(f"{qn('w:trPr')}/{qn('w:gridAfter')}")
        if grid_after is not None:
            row_data.extend([""] * int(grid_after.get(qn("w:val"), "0")))
        table_data.append(row_data)

    # Word Compare can span adjacent cells across a deleted column.
    # Only a cell starting there (even an empty one) needs its own slot.
    removed = deleted_slots - live_starts
    if removed:
        for row in table_data:
            row[:] = [cell for i, cell in enumerate(row) if i not in removed]
        return [row for row in table_data if row]
    return table_data


def _extract_image_blocks(
    para: DocxParagraph,
    filename: str,
) -> list[DataBlock]:
    """Extract image blocks from a paragraph (both modern ``w:drawing``
    and legacy ``w:pict`` / VML formats).

    Each picture is read once. A picture inside a text box is not read
    again through the text box's own ``w:drawing``. The branches of an
    ``mc:AlternateContent`` are copies of the same content (Word saves a
    text box both as DrawingML and as a VML fallback), so only the first
    branch that holds a picture is read, the choices before the fallback.
    Pictures in tracked deletions or move sources are skipped.
    DrawingML pictures come before VML ones.

    Args:
        para (`DocxParagraph`):
            The python-docx paragraph to read.
        filename (`str`):
            The source filename, used as each block's name.

    Returns:
        `list[DataBlock]`:
            One block per picture that could be read.
    """
    from docx.oxml.ns import qn

    drawing_tag = qn("w:drawing")
    pict_tag = qn("w:pict")
    blip_tag = qn("a:blip")
    imagedata_tag = _VML_NS + "imagedata"
    removed_tags = {qn("w:del"), qn("w:moveFrom")}

    def iter_pictures(
        element: Any,
        in_drawing: bool = False,
        in_pict: bool = False,
    ) -> Iterator[Any]:
        """Visit the pictures of one readable branch, each once."""
        if element.tag in removed_tags or _is_deleted_table_element(element):
            return
        if element.tag == blip_tag:
            if in_drawing and element.get(qn("r:embed")):
                yield element
        elif element.tag == imagedata_tag:
            if in_pict and element.get(qn("r:id")):
                yield element
        elif element.tag == _MC_ALTERNATE_CONTENT:
            for branch in element:
                pictures = list(iter_pictures(branch, in_drawing, in_pict))
                if pictures:
                    yield from pictures
                    break
        else:
            in_drawing = in_drawing or element.tag == drawing_tag
            in_pict = in_pict or element.tag == pict_tag
            for child in element:
                yield from iter_pictures(child, in_drawing, in_pict)

    pictures = list(iter_pictures(para._element))
    blocks: list[DataBlock] = []

    for blip in pictures:
        if blip.tag != blip_tag:
            continue
        try:
            part = para.part.related_parts[blip.get(qn("r:embed"))]
            media_type = part.content_type or _guess_image_media_type(
                part.blob,
            )
            blocks.append(
                DataBlock(
                    source=Base64Source(
                        media_type=media_type,
                        data=base64.b64encode(part.blob).decode("utf-8"),
                    ),
                    name=filename,
                ),
            )
        except Exception as e:
            logger.warning("Failed to extract image: %s", e)

    for imagedata in pictures:
        if imagedata.tag != imagedata_tag:
            continue
        try:
            part = para.part.related_parts[imagedata.get(qn("r:id"))]
            media_type = part.content_type or _guess_image_media_type(
                part.blob,
            )
            blocks.append(
                DataBlock(
                    source=Base64Source(
                        media_type=media_type,
                        data=base64.b64encode(part.blob).decode("utf-8"),
                    ),
                    name=filename,
                ),
            )
        except Exception as e:
            logger.warning("Failed to extract VML image: %s", e)

    return blocks


def _body_elements(body: Any) -> Iterator[Any]:
    """Yield the top-level content elements of a document body.

    Block-level content controls (``w:sdt`` — how Word writes its
    automatic table of contents and every developer-mode block control)
    are containers, not content: their ``w:sdtContent`` children are
    yielded in their place, recursively, so a control cannot hide a
    paragraph or a table.  Inline ``w:sdt`` needs no handling here, as
    its runs are already descendants of the paragraph holding it.

    Args:
        body (`Any`):
            The ``w:body`` element of a python-docx document.

    Yields:
        `Any`:
            Each body child, with content controls replaced by theirs.
    """
    from docx.oxml.ns import qn

    for element in body:
        if element.tag == qn("w:sdt"):
            content = element.find(qn("w:sdtContent"))
            if content is not None:
                yield from _body_elements(content)
        else:
            yield element


def _has_visible_drawing(element: Any) -> bool:
    """Check whether a paragraph triggers the image extraction pass."""
    return bool(
        element.xpath(
            "(.//w:drawing | .//w:pict)"
            "[not(ancestor::w:del or ancestor::w:moveFrom)]",
        ),
    )


def _merge_deleted_paragraph_marks(
    doc: WordDocument,
    filename: str,
    *,
    include_image: bool,
) -> Iterator[tuple[Any, list[DataBlock]]]:
    """Join body paragraphs before trimming their boundary whitespace.

    Accumulate runs in the first paragraph and keep the last paragraph's
    properties. A table or an image section ends the current text block.
    Yield each element with the pictures that end its paragraph.
    """
    from docx.oxml import CT_P
    from docx.text.paragraph import Paragraph

    pending = None
    for element in _body_elements(doc.element.body):
        if not isinstance(element, CT_P):
            # Range markers can sit between paragraphs without a break.
            if pending is not None and element.tag not in _RANGE_MARKERS:
                yield pending, []
                pending = None
            yield element, []
            continue

        # Inspect only the new paragraph, even in a long chain of edits.
        pictures = []
        if include_image and _has_visible_drawing(element):
            # A drawing can be a text box without any pictures.
            pictures = _extract_image_blocks(Paragraph(element, doc), filename)
        join_next = (
            not pictures
            and element.pPr is not None
            and element.xpath("./w:pPr/w:rPr/w:del")
        )
        if pending is not None:
            pending.remove(pending.pPr)
            if element.pPr is not None:
                pending.insert(0, element.pPr)
            pending.extend(list(element))
            element = pending

        if join_next:
            pending = element
        else:
            yield element, pictures
            pending = None

    if pending is not None:
        yield pending, []


class WordParser(ParserBase):
    """Parser for Word ``.docx`` files.

    Document order is preserved.  Elements are visited sequentially and
    grouped into a minimum number of sections:

    - **Paragraphs** contribute to one running text section.
    - **Tables** are rendered as Markdown or JSON and, depending on
      ``separate_table``, either merged into the running text or emitted
      as standalone text sections.
    - **Images** emit standalone :class:`Section` instances holding a
      :class:`DataBlock` with the base64-encoded image bytes.
    """

    supported_media_types: list[str] = [
        "application/vnd.openxmlformats-officedocument.wordprocessingml"
        ".document",
    ]

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return ``[".docx"]`` — the only format ``python-docx`` reads."""
        return [".docx"]

    def __init__(
        self,
        include_image: bool = True,
        separate_table: bool = False,
        table_format: Literal["markdown", "json"] = "markdown",
    ) -> None:
        """Initialize the Word parser.

        Args:
            include_image (`bool`, defaults to ``True``):
                When ``True``, embedded images are emitted as
                :class:`DataBlock` sections.  Set to ``False`` to keep
                a text-only index.
            separate_table (`bool`, defaults to ``False``):
                When ``True``, each table becomes its own text section,
                never merged with surrounding paragraphs.
            table_format (`Literal["markdown", "json"]`, defaults to
                ``"markdown"``):
                How to render tables.  ``"markdown"`` uses pipe-table
                syntax, escaping pipes and rendering cell line breaks
                as ``<br>``; ``"json"`` emits a JSON array prefixed with
                a ``<system-info>`` marker and preserves extracted cell
                strings without Markdown rendering.

        Raises:
            `ValueError`: If ``table_format`` is not one of
                ``"markdown"`` / ``"json"``.
        """
        if table_format not in ("markdown", "json"):
            raise ValueError(
                "The table_format must be one of 'markdown' or 'json', "
                f"got {table_format!r}.",
            )
        self.include_image = include_image
        self.separate_table = separate_table
        self.table_format = table_format

    async def parse(
        self,
        file: bytes | str,
        filename: str,
    ) -> list[Section]:
        """Parse a DOCX file into a list of :class:`Section` objects.

        Args:
            file (`bytes | str`):
                Either the raw DOCX bytes, or a filesystem path to the
                DOCX file.
            filename (`str`):
                The source filename, copied into each Section's
                :attr:`Section.source`.

        Returns:
            `list[Section]`:
                Sections in document order.

        Raises:
            `FileNotFoundError`: If ``file`` is a ``str`` pointing to
                a path that does not exist.
            `ImportError`: If :mod:`python-docx` is not installed.
            `ValueError`: If the bytes cannot be parsed.
        """
        try:
            from docx import Document as DocxDocument
            from docx.oxml import CT_P, CT_Tbl
            from docx.text.paragraph import Paragraph
            from docx.table import Table
        except ImportError as e:
            raise ImportError(
                "Please install python-docx to use the Word parser. "
                "You can install it by `pip install python-docx` (or "
                "`pip install agentscope[rag]`).",
            ) from e

        if isinstance(file, str):
            with open(file, "rb") as fp:
                file = fp.read()

        try:
            doc = DocxDocument(io.BytesIO(file))
        except Exception as e:  # pylint: disable=broad-except
            raise ValueError(
                f"Failed to parse {filename!r} as DOCX: {e}",
            ) from e

        sections: list[Section] = []
        text_buffer: list[str] = []

        def flush_text() -> None:
            while text_buffer and text_buffer[-1] == "":
                text_buffer.pop()
            if not text_buffer:
                return
            sections.append(
                Section(
                    content=TextBlock(text="\n".join(text_buffer)),
                    source=filename,
                    metadata={},
                ),
            )
            text_buffer.clear()

        for element, pictures in _merge_deleted_paragraph_marks(
            doc,
            filename,
            include_image=self.include_image,
        ):
            if isinstance(element, CT_P):
                para = Paragraph(element, doc)

                text = _extract_text_from_paragraph(para)
                if text:
                    text_buffer.append(text)
                elif text_buffer and _is_blank_paragraph(para):
                    # A blank line in Word: an empty <w:p>, a run holding
                    # only spaces, or a run holding only <w:br/>/<w:cr/>.
                    text_buffer.append("")

                if pictures:
                    flush_text()
                    for block in pictures:
                        sections.append(
                            Section(
                                content=block,
                                source=filename,
                                metadata={
                                    "media_type": block.source.media_type,
                                },
                            ),
                        )

            elif isinstance(element, CT_Tbl):
                table_data = _extract_table_data(Table(element, doc))
                render_table = (
                    _table_to_markdown
                    if self.table_format == "markdown"
                    else _table_to_json
                )
                # Wrapped rows may contain pictures even without text rows.
                rendered = render_table(table_data) if table_data else ""

                if rendered:
                    if self.separate_table:
                        flush_text()
                        sections.append(
                            Section(
                                content=TextBlock(text=rendered),
                                source=filename,
                                metadata={},
                            ),
                        )
                    else:
                        text_buffer.append(rendered)

                # Images pasted into table cells live under the table's
                # ``w:p`` elements, not under body-level paragraphs; without
                # this pass they are silently dropped.
                if self.include_image:
                    image_blocks: list[DataBlock] = []
                    for p_elem in element.xpath(
                        f"{_TABLE_PARAGRAPHS}"
                        "[not(ancestor::w:del or ancestor::w:moveFrom)]",
                    ):
                        image_blocks.extend(
                            _extract_image_blocks(
                                Paragraph(p_elem, doc),
                                filename,
                            ),
                        )
                    if image_blocks:
                        flush_text()
                        for block in image_blocks:
                            sections.append(
                                Section(
                                    content=block,
                                    source=filename,
                                    metadata={
                                        "media_type": (
                                            block.source.media_type
                                        ),
                                    },
                                ),
                            )

        flush_text()
        return sections
