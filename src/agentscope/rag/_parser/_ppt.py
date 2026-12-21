# -*- coding: utf-8 -*-
"""PowerPoint (.pptx) file parser.

Walks the deck slide-by-slide and emits one :class:`Section` per
contiguous content block — adjacent text runs (and, by default,
tables) are merged into a single text section; embedded images are
emitted as their own :class:`DataBlock` sections.  Each section's
metadata carries the slide index (starting at 1) for later citation.

Mirrors the knob set of the v1 ``PowerPointReader``:
``include_image``, ``separate_table``, ``table_format``,
``slide_prefix``, ``slide_suffix``.  Chunking is **not** done here —
long text stays intact inside a section and is split downstream by a
:class:`~agentscope.rag.ChunkerBase`.
"""
import base64
import io
from collections.abc import Callable, Iterator
from typing import Any, Literal, NamedTuple

from ..._logging import logger
from ...message import Base64Source, DataBlock, TextBlock
from .._document import Section
from ._base import ParserBase
from ._utils import (
    _guess_image_media_type,
    _table_to_json,
    _table_to_markdown,
)

_MC_NS = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_DGM_NS = "{http://schemas.openxmlformats.org/drawingml/2006/diagram}"
_SMARTART_URI = "http://schemas.openxmlformats.org/drawingml/2006/diagram"
# The shape elements python-pptx has a shape class for. It also lists
# ``p:contentPart`` (ink) as a shape, but has no class for it.
_SHAPE_TAGS = frozenset(
    "{http://schemas.openxmlformats.org/presentationml/2006/main}" + tag
    for tag in ("sp", "grpSp", "graphicFrame", "cxnSp", "pic")
)


class _ShapeContent(NamedTuple):
    """Inline text or a standalone section, pending branch selection."""

    value: str | Section
    prefer_fallback: bool = False


def _read_shapes(
    shapes: Any,
    parent: Any,
    read_leaf: Callable[[Any], _ShapeContent | None],
) -> Iterator[_ShapeContent]:
    """Yield shapes in document order after choosing alternate content.

    python-pptx skips shapes wrapped in ``mc:AlternateContent``, such as a
    text box holding an equation. Prefer the first readable branch, keeping
    chart titles and labels without values if the alternatives are empty.
    """
    for element in parent.iterchildren():
        if element.tag == _MC_NS + "AlternateContent":
            branches = element.iterchildren(
                _MC_NS + "Choice",
                _MC_NS + "Fallback",
            )
            deferred: list[_ShapeContent] = []
            for branch in branches:
                items = list(_read_shapes(shapes, branch, read_leaf))
                if any(not item.prefer_fallback for item in items):
                    yield from items
                    break
                if not deferred:
                    deferred = items
            else:
                yield from deferred
        elif element.tag in _SHAPE_TAGS:
            # pylint: disable-next=protected-access
            shape = shapes._shape_factory(element)
            if hasattr(shape, "shapes"):
                children = shape.shapes
                yield from _read_shapes(children, children.element, read_leaf)
            else:
                item = read_leaf(shape)
                if item is not None:
                    yield item


def _normalise_breaks(text: str) -> str:
    """Normalise PowerPoint line-break characters to ``\n``.

    ``python-pptx`` renders an ``<a:br/>`` element - what the
    PowerPoint UI produces for Shift+Enter - as a vertical tab, and
    ``paragraph.text`` / ``cell.text`` hand that character straight
    through. Left in place it both embeds a control character in the
    extracted text and glues the two lines together, so they are
    embedded as one token run.

    Args:
        text (`str`):
            The raw text of a paragraph or a table cell.

    Returns:
        `str`:
            The text with ``\r\n``, ``\r`` and ``\v``
            replaced by ``\n``.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\v", "\n")


def _extract_table_rows(table: Any, *, strip_cells: bool) -> list[list[str]]:
    """Read a python-pptx table into a 2-D ``list[list[str]]``.

    Covered cells of a merged region emit ``""`` rather than their text.
    PowerPoint can retain text in covered grid cells that is never shown
    on the slide, so skipping them avoids indexing hidden content while
    keeping each row aligned with the header columns.  The merge-origin
    cell is read like any other cell.

    Args:
        table (`Any`):
            The python-pptx ``Table`` object.
        strip_cells (`bool`):
            Whether to trim cell text for Markdown rendering.

    Returns:
        `list[list[str]]`:
            One inner list per row; per-cell line breaks are
            normalised to ``\\n``.
    """
    rows: list[list[str]] = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            if cell.is_spanned:
                cells.append("")
                continue
            text = cell.text.strip() if strip_cells else cell.text
            cells.append(_normalise_breaks(text))
        rows.append(cells)
    return rows


def _extract_image_data(shape: Any) -> tuple[bytes, str] | None:
    """Return a picture's bytes and MIME type, or ``None``.

    Args:
        shape (`Any`):
            A python-pptx shape.  Non-picture shapes return ``None``.

    Returns:
        `tuple[bytes, str] | None`:
            The raw image bytes and their MIME type, falling back to
            byte inspection when image metadata is unavailable. Returns
            ``None`` when ``shape`` is not a picture or is unreadable.
    """
    from pptx.shapes.picture import Picture

    # PlaceholderPicture inherits Picture but reports PLACEHOLDER, not
    # PICTURE. Empty placeholders do not inherit Picture.
    if not isinstance(shape, Picture):
        return None
    try:
        image = shape.image
        image_bytes = image.blob
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Failed to extract image from PPT shape: %s", e)
        return None
    try:
        media_type = image.content_type
    except Exception:  # pylint: disable=broad-except
        # MIME metadata may be unavailable even when the bytes are readable.
        media_type = None
    return image_bytes, media_type or _guess_image_media_type(image_bytes)


def _series_name(series: Any) -> str:
    """Read a cached series name or its inline c:tx/c:v equivalent."""
    if name := series.name:
        return name
    # pylint: disable-next=protected-access
    return series._element.xpath("string(./c:tx/c:v)")


def _chart_columns(
    sources: list[tuple[Any, str]],
) -> list[dict[int, str]]:
    """Read sparse numeric caches, including inline data and error cells.

    Args:
        sources (list):
            Series and numeric field for each output column.

    Returns:
        list: One dictionary of values keyed by point index per column.
    """
    from pptx.oxml.ns import qn

    columns: list[dict[int, str]] = []
    for series, field in sources:
        # pylint: disable-next=protected-access
        caches = series._element.xpath(
            f"./c:{field}/c:numRef/c:numCache | ./c:{field}/c:numLit",
        )
        values: dict[int, str] = {}
        for cache in caches:
            for point in cache.findall(qn("c:pt")):
                index = int(point.get("idx"))
                text = (point.findtext(qn("c:v")) or "").strip()
                if not text:
                    continue
                try:
                    values[index] = str(float(text))
                except ValueError:
                    # Preserve Excel errors such as #N/A in their own cell.
                    values[index] = text
        columns.append(values)
    return columns


def _chart_indices(columns: list[dict[int, str]]) -> list[int]:
    """Visit stored points only, regardless of ptCount or gaps in indices."""
    return sorted({index for column in columns for index in column})


def _extract_xy_chart_rows(plot: Any, bubble: bool) -> list[list[str]]:
    """Read scatter/bubble points in series order, aligned by cache index.

    Args:
        plot (`Any`):
            The python-pptx scatter or bubble plot.
        bubble (`bool`):
            Whether to include the bubble size column.

    Returns:
        `list[list[str]]`:
            A header followed by one row per point, in series/point order.
    """
    fields = ["xVal", "yVal", "bubbleSize"] if bubble else ["xVal", "yVal"]
    rows = [["Series", "X", "Y", "Size"] if bubble else ["Series", "X", "Y"]]
    for series in plot.series:
        columns = _chart_columns([(series, field) for field in fields])
        name = _series_name(series)
        rows.extend(
            [name, *(column.get(index, "") for column in columns)]
            for index in _chart_indices(columns)
        )
    return rows


def _chart_categories(plot: Any) -> list[dict[int, str]]:
    """Read shared category labels without combining unrelated ranges."""
    from pptx.oxml.ns import qn

    levels: list[dict[int, str]] = []
    reference = ""
    # python-pptx only checks the first series, which may lack a cache.
    # pylint: disable-next=protected-access
    for cat in plot._element.xpath("./c:ser/c:cat"):
        formula = cat.xpath("string(./*/c:f)").strip()
        if reference and formula != reference:
            continue
        reference = formula
        if next(cat.iter(qn("c:pt")), None) is None:
            continue
        # OOXML orders levels from the leaf up to the root.
        nodes = list(cat.iter(qn("c:lvl"))) or [cat]
        if not levels:
            levels = [{} for _ in nodes]
        if len(nodes) != len(levels):
            continue
        for level, labels in zip(reversed(nodes), levels):
            for point in level.iter(qn("c:pt")):
                index = int(point.get("idx"))
                if not labels.get(index, "").strip():
                    labels[index] = point.findtext(qn("c:v")) or ""
        if not reference:
            # Inline labels have no range to match against another series.
            break
    return levels


def _extract_category_chart_rows(plot: Any) -> tuple[list[list[str]], bool]:
    """Return aligned rows and whether any series has cached values."""
    series = list(plot.series)
    if not series:
        return [], False
    columns = _chart_columns([(item, "val") for item in series])
    levels = _chart_categories(plot)
    indices = _chart_indices(levels + columns)
    leaves = levels.pop() if levels else {}
    header = (
        [f"Category {n + 1}" for n in range(len(levels) + 1)]
        if levels
        else ["Category"]
    )
    rows = [header + [_series_name(item) for item in series]]
    parents = [""] * len(levels)
    for index in indices:
        # Parents span rows until the next group. A missing leaf stays blank.
        new_group = False
        for depth, level in enumerate(levels):
            if new_group or index in level:
                parents[depth] = level.get(index, "")
                new_group = True
        row = [*parents, leaves.get(index, "")]
        row.extend(column.get(index, "") for column in columns)
        if any(cell.strip() for cell in row):
            rows.append(row)
    return rows, any(columns)


def _extract_chart_text(chart: Any, table_format: str) -> tuple[str, bool]:
    """Render a native chart's title and cached data as text.

    Each plot uses its own categories and series, including in combination
    charts. Hierarchical category levels become separate columns. Values
    come from the saved chart cache; embedded workbooks are not evaluated.
    XY and bubble plots use one row per point with its series name, X/Y
    coordinates and, for bubbles, size.

    Args:
        chart (`Any`):
            The python-pptx Chart object.
        table_format (`str`):
            The table rendering format, ``"markdown"`` or ``"json"``.

    Returns:
        tuple: Rendered text and whether to prefer a readable fallback.
    """
    from pptx.chart.plot import BubblePlot, XyPlot

    blocks: list[str] = []
    if chart.has_title:
        title = chart.chart_title
        if title.has_text_frame:
            text = title.text_frame.text
        else:
            # A linked title stores its last value in the string cache.
            # pylint: disable-next=protected-access
            text = title._element.xpath(
                "string(./c:tx/c:strRef/c:strCache/c:pt/c:v)",
            )
        text = _normalise_breaks(text).strip()
        if text:
            blocks.append(text)

    render = (
        _table_to_markdown if table_format == "markdown" else _table_to_json
    )
    plots = chart.plots
    has_values = False
    # Iteration would construct an unsupported plot before entering the try.
    # pylint: disable-next=consider-using-enumerate
    for index in range(len(plots)):
        try:
            plot = plots[index]
            if isinstance(plot, (BubblePlot, XyPlot)):
                rows = _extract_xy_chart_rows(
                    plot,
                    isinstance(plot, BubblePlot),
                )
                plot_has_values = len(rows) > 1
            else:
                rows, plot_has_values = _extract_category_chart_rows(plot)
            if len(rows) > 1:
                blocks.append(render(rows))
                has_values = has_values or plot_has_values
        except (ValueError, NotImplementedError) as exc:
            logger.warning("Skipping chart plot %d: %s", index, exc)
    return "\n".join(blocks), not has_values


def _extract_smartart_text(shape: Any) -> str | None:
    """Return the text of a SmartArt diagram, or ``None`` if the shape
    holds none.

    python-pptx has no SmartArt support: the diagram is a plain
    ``graphicFrame`` whose ``a:graphicData`` points at a related
    ``diagramData`` part holding the points and their connections. Every
    point with text becomes one or more lines, indented by its depth in
    the diagram (a connection runs from the parent point to its child;
    the ``doc`` root point does not count as a level).
    Diagrams without any text yield ``None`` so that the
    ``mc:Fallback`` picture, if any, is used instead.

    Args:
        shape (`Any`):
            The shape to inspect.

    Returns:
        `str | None`:
            The diagram text, or ``None`` when the shape is not a
            SmartArt diagram or the diagram has no text.
    """
    # pylint: disable-next=protected-access
    graphic_data = shape._element.find(f"{_A_NS}graphic/{_A_NS}graphicData")
    if graphic_data is None or graphic_data.get("uri") != _SMARTART_URI:
        return None
    rel_ids = graphic_data.find(_DGM_NS + "relIds")
    data_id = None if rel_ids is None else rel_ids.get(_R_NS + "dm")
    if data_id is None or data_id not in shape.part.rels:
        logger.warning("SmartArt diagram without a data part is skipped.")
        return None
    from lxml import etree

    root = etree.fromstring(shape.part.rels[data_id].target_part.blob)

    # The ``doc`` point is the diagram root rather than a visible node,
    # so its children are not indented.
    roots = {
        point.get("modelId")
        for point in root.iter(_DGM_NS + "pt")
        if point.get("type") == "doc"
    }
    parents: dict[str, str] = {}
    for connection in root.iter(_DGM_NS + "cxn"):
        if connection.get("srcId") not in roots:
            parents.setdefault(
                connection.get("destId"),
                connection.get("srcId"),
            )

    lines: list[str] = []
    depths: dict[str, int] = {}
    for point in root.iter(_DGM_NS + "pt"):
        paragraphs = []
        for para in point.iter(_A_NS + "p"):
            text = "".join(
                run.text or "" for run in para.iter(_A_NS + "t")
            ).strip()
            if text:
                paragraphs.append(text)
        if not paragraphs:
            continue
        model_id = point.get("modelId")
        chain: list[str] = []
        current = model_id
        while (
            current in parents
            and current not in depths
            and current not in chain
        ):
            chain.append(current)
            current = parents[current]
        base = depths.get(current, 0)
        for level, node in enumerate(reversed(chain), 1):
            depths[node] = base + level
        depths.setdefault(model_id, 0)
        indent = "  " * depths[model_id]
        lines.extend(indent + paragraph for paragraph in paragraphs)
    if not lines:
        return None
    return "\n".join(lines)


class PPTParser(ParserBase):
    """Parser for PowerPoint ``.pptx`` files.

    Slide order is preserved.  Within a slide, shapes are visited in
    document order and grouped into a minimum number of sections:

    - **Text** shapes and **table** shapes contribute to one running
      text section.  When ``separate_table=True`` a table closes the
      running section and starts a new one of its own.
      Blank paragraphs within a text frame are preserved between non-empty
      paragraphs, but ignored at the start and end of the frame.
    - **Charts** (such as column, bar, line, and pie charts)
      contribute their title, category labels, series names and cached
      numeric values as tables, using ``table_format`` and
      ``separate_table``. Scatter/XY charts use series, X and Y columns;
      bubble charts also include size. Point order is preserved per series.
      Gaps with no cached points are omitted. Missing cells within a
      populated row stay blank.
      Cached values use the underlying numbers, so dates may be serial
      numbers and percentages may be fractions. Error cells such as
      ``#N/A`` retain their text. Embedded workbooks are not recalculated.
    - **Picture** shapes emit a standalone :class:`Section` whose
      ``content`` is a :class:`DataBlock` holding the base64-encoded
      image bytes.

    ``slide_prefix`` / ``slide_suffix`` are wrapped around each
    slide's text content (the prefix is prepended to the slide's
    first text section, the suffix is appended to its last text
    section). Slides without text do not emit wrapper-only sections.
    Use ``None`` on either to disable wrapping.

    Set ``include_speaker_notes=True`` to emit each slide's speaker
    notes in a separate text section after its visible content.
    """

    supported_media_types: list[str] = [
        "application/vnd.openxmlformats-officedocument.presentationml"
        ".presentation",
    ]

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return ``[".pptx"]`` — the only format ``python-pptx``
        reads."""
        return [".pptx"]

    def __init__(
        self,
        include_image: bool = True,
        separate_table: bool = False,
        table_format: Literal["markdown", "json"] = "markdown",
        slide_prefix: str | None = "<slide index={index}>",
        slide_suffix: str | None = "</slide>",
        *,
        include_speaker_notes: bool = False,
    ) -> None:
        """Initialize the PowerPoint parser.

        Args:
            include_image (`bool`, defaults to ``True``):
                When ``True``, picture shapes are emitted as
                :class:`DataBlock` sections.  Set to ``False`` to keep
                a text-only index.
            separate_table (`bool`, defaults to ``False``):
                When ``True``, each table or chart becomes its own text
                section, never merged with surrounding text.
            table_format (`Literal["markdown", "json"]`, defaults to
                ``"markdown"``):
                How to render tables and chart data. ``"markdown"`` uses
                pipe-table syntax, escaping pipes and rendering cell line
                breaks as ``<br>``; ``"json"`` emits a JSON array prefixed with
                a ``<system-info>`` marker and preserves extracted cell
                strings without Markdown rendering.
            slide_prefix (`str | None`, defaults to
                ``"<slide index={index}>"``):
                Prepended to the first text section of each slide.
                Supports the ``{index}`` placeholder (starting at 1).  Use
                ``None`` to disable.
            slide_suffix (`str | None`, defaults to ``"</slide>"``):
                Appended to the last visible text section of each
                slide. Use ``None`` to disable.
            include_speaker_notes (`bool`, defaults to ``False``):
                Emit nonblank speaker notes as separate text sections
                after the corresponding slide content.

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
        self.slide_prefix = slide_prefix
        self.slide_suffix = slide_suffix
        self.include_speaker_notes = include_speaker_notes

    async def parse(
        self,
        file: bytes | str,
        filename: str,
    ) -> list[Section]:
        """Parse a PPTX file into a list of :class:`Section` objects.

        Args:
            file (`bytes | str`):
                Either the raw PPTX bytes, or a filesystem path to
                the PPTX file.
            filename (`str`):
                The source filename, copied into each Section's
                :attr:`Section.source`.

        Returns:
            `list[Section]`:
                Sections in deck order.  Text sections carry
                ``{"slide": <starting at 1>}``; image sections add
                ``{"media_type": "image/..."}``. Speaker notes sections
                add ``{"speaker_notes": True}``.

        Raises:
            `FileNotFoundError`: If ``file`` is a ``str`` pointing to
                a path that does not exist.
            `ImportError`: If :mod:`python-pptx` is not installed.
            `ValueError`: If the bytes cannot be parsed.
        """
        if isinstance(file, str):
            with open(file, "rb") as fp:
                file = fp.read()

        try:
            from pptx import Presentation
            from pptx.exc import InvalidXmlError
        except ImportError as e:
            raise ImportError(
                "Please install python-pptx to use the PowerPoint "
                "parser. You can install it by "
                "`pip install python-pptx` (or "
                "`pip install agentscope[rag]`).",
            ) from e

        try:
            prs = Presentation(io.BytesIO(file))
        except Exception as e:  # pylint: disable=broad-except
            raise ValueError(
                f"Failed to parse {filename!r} as PPTX: {e}",
            ) from e

        sections: list[Section] = []
        try:
            for slide_idx, slide in enumerate(prs.slides):
                sections.extend(
                    self._parse_slide(slide, slide_idx, filename),
                )
        except InvalidXmlError as e:
            raise ValueError(
                f"Failed to parse {filename!r} as PPTX: {e}",
            ) from e
        return sections

    # ------------------------------------------------------------------
    # Slide-level parsing
    # ------------------------------------------------------------------

    def _parse_slide(
        self,
        slide: Any,
        slide_idx: int,
        filename: str,
    ) -> list[Section]:
        """Walk one slide and return its ordered sections."""
        slide_no = slide_idx + 1
        prefix = (
            self.slide_prefix.format(index=slide_no)
            if self.slide_prefix is not None
            else ""
        )

        slide_sections: list[Section] = []
        # ``text_buffer`` accumulates the running text section; it is
        # flushed whenever an image arrives, the slide ends, or
        # ``separate_table`` forces a break around a table shape.
        text_buffer: list[str] = []

        def flush_text() -> None:
            if not text_buffer:
                return
            slide_sections.append(
                Section(
                    content=TextBlock(text="\n".join(text_buffer)),
                    source=filename,
                    metadata={"slide": slide_no},
                ),
            )
            text_buffer.clear()

        def read_leaf(shape: Any) -> _ShapeContent | None:
            """Extract a shape without committing it to the slide yet."""
            # 1. Pictures always occupy a standalone section.
            if self.include_image:
                image_data = _extract_image_data(shape)
                if image_data is not None:
                    image_bytes, media_type = image_data
                    data = base64.b64encode(image_bytes).decode("utf-8")
                    return _ShapeContent(
                        Section(
                            content=DataBlock(
                                source=Base64Source(
                                    media_type=media_type,
                                    data=data,
                                ),
                                name=filename,
                            ),
                            source=filename,
                            metadata={
                                "slide": slide_no,
                                "media_type": media_type,
                            },
                        ),
                    )

            # 2. Tables and charts may be inline or standalone.
            has_chart = getattr(shape, "has_chart", False)
            if has_chart or getattr(shape, "has_table", False):
                prefer_fallback = False
                try:
                    if has_chart:
                        rendered, prefer_fallback = _extract_chart_text(
                            shape.chart,
                            self.table_format,
                        )
                    else:
                        rows = _extract_table_rows(
                            shape.table,
                            strip_cells=self.table_format == "markdown",
                        )
                        rendered = (
                            _table_to_markdown(rows)
                            if self.table_format == "markdown"
                            else _table_to_json(rows)
                        )
                except Exception as e:  # pylint: disable=broad-except
                    logger.warning(
                        "Failed to extract %s from slide %d: %s",
                        "chart" if has_chart else "table",
                        slide_no,
                        e,
                    )
                    return None
                if not rendered:
                    return None
                if not self.separate_table:
                    return _ShapeContent(rendered, prefer_fallback)
                return _ShapeContent(
                    Section(
                        content=TextBlock(text=rendered),
                        source=filename,
                        metadata={"slide": slide_no},
                    ),
                    prefer_fallback,
                )

            # 3. SmartArt diagrams keep their text in a related part.
            try:
                smartart = _extract_smartart_text(shape)
            except Exception as e:  # pylint: disable=broad-except
                logger.warning(
                    "Failed to extract SmartArt from slide %d: %s",
                    slide_no,
                    e,
                )
                smartart = None
            if smartart:
                return _ShapeContent(smartart)

            # 4. Text frames.
            if getattr(shape, "has_text_frame", False):
                try:
                    text = "\n".join(
                        _normalise_breaks(para.text).strip()
                        for para in shape.text_frame.paragraphs
                    ).strip("\n")
                except Exception as e:  # pylint: disable=broad-except
                    logger.warning(
                        "Failed to extract text from shape in slide %d: %s",
                        slide_no,
                        e,
                    )
                    return None
                if text:
                    return _ShapeContent(text)
            return None

        shapes = slide.shapes
        for item in _read_shapes(shapes, shapes.element, read_leaf):
            if isinstance(item.value, Section):
                flush_text()
                slide_sections.append(item.value)
            else:
                text_buffer.append(item.value)

        flush_text()
        # Decorate real text only: wrappers are not indexable slide content.
        text_blocks = [
            section.content
            for section in slide_sections
            if isinstance(section.content, TextBlock)
        ]
        if text_blocks:
            if prefix:
                text_blocks[0].text = f"{prefix}\n{text_blocks[0].text}"
            if self.slide_suffix is not None:
                text_blocks[-1].text += f"\n{self.slide_suffix}"
        if self.include_speaker_notes and slide.has_notes_slide:
            notes_frame = slide.notes_slide.notes_text_frame
            notes = (
                _normalise_breaks(notes_frame.text).strip()
                if notes_frame is not None
                else ""
            )
            if notes:
                slide_sections.append(
                    Section(
                        content=TextBlock(text=notes),
                        source=filename,
                        metadata={"slide": slide_no, "speaker_notes": True},
                    ),
                )
        return slide_sections
