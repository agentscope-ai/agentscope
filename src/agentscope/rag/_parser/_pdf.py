# -*- coding: utf-8 -*-
"""PDF file parser.

One :class:`Section` per page so a downstream
:class:`~agentscope.rag.ChunkerBase` never combines text across page
boundaries.  Each section's :attr:`Section.metadata` carries the
page number (starting at 1) for later citation.  When ``include_image``
is enabled, every embedded image of a page becomes its own
:class:`DataBlock` section right after the page's text.
"""
import base64
import io
from typing import Any

from ..._logging import logger
from ...message import Base64Source, DataBlock, TextBlock
from .._document import Section
from ._base import ParserBase
from ._utils import _guess_image_media_type


def _page_images(page: Any) -> list[tuple[bytes, str]]:
    """Return the embedded images of one PDF page.

    pypdf needs Pillow to decode image streams; a page whose images
    cannot be read is logged and yields no images instead of failing
    the whole document.

    Args:
        page (`Any`):
            A pypdf page object.

    Returns:
        `list[tuple[bytes, str]]`:
            Pairs of raw image bytes and their IANA media type, in page
            order.  Images that cannot be read are skipped.
    """
    try:
        images = list(page.images)
    except Exception as e:  # pylint: disable=broad-except
        logger.warning("Failed to read the images of a PDF page: %s", e)
        return []
    result: list[tuple[bytes, str]] = []
    for image in images:
        try:
            data = image.data
        except Exception as e:  # pylint: disable=broad-except
            logger.warning("Failed to read an embedded PDF image: %s", e)
            continue
        if data:
            result.append((data, _guess_image_media_type(data)))
    return result


class PDFParser(ParserBase):
    """Parser for PDF files.

    Returns one :class:`Section` per page.  Empty / image-only pages
    still produce a Section (with empty text) so the page → section
    correspondence stays exact — downstream chunkers naturally drop
    empty content.

    When ``include_image=True`` the images embedded in each page are
    emitted as standalone :class:`DataBlock` sections (with
    ``media_type`` in the metadata) after that page's text, so scanned
    pages and diagrams are indexed alongside the text.  Images are
    collected per page: an image drawn on several pages appears once
    per page, next to the text it belongs to.

    Requires :mod:`pypdf`; install with ``pip install pypdf`` (or via
    the ``agentscope[rag]`` extra).  Image extraction additionally
    requires :mod:`Pillow`.
    """

    supported_media_types: list[str] = ["application/pdf"]

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return the canonical ``.pdf`` extension."""
        return [".pdf"]

    def __init__(self, include_image: bool = False) -> None:
        """Initialize the PDF parser.

        Args:
            include_image (`bool`, defaults to ``False``):
                Whether to emit the images embedded in each page as
                standalone :class:`DataBlock` sections.  Defaults to
                ``False`` so text-only output is unchanged.
        """
        self.include_image = include_image

    async def parse(
        self,
        file: bytes | str,
        filename: str,
    ) -> list[Section]:
        """Read the PDF bytes and return one Section per page.

        Args:
            file (`bytes | str`):
                Either the raw PDF bytes, or a filesystem path to
                the PDF file.
            filename (`str`):
                The source filename, copied verbatim into each
                Section's :attr:`Section.source` field.

        Returns:
            `list[Section]`:
                One Section per page, in document order.  Each
                section's metadata holds ``{"page": <starting at 1>}``;
                image sections add ``{"media_type": "image/..."}`` and
                follow the text section of their page.

        Raises:
            `FileNotFoundError`: If ``file`` is a ``str`` pointing to
                a path that does not exist.
            `ImportError`: If :mod:`pypdf` is not installed, or
                :mod:`Pillow` is missing when ``include_image=True``.
            `ValueError`: If the bytes cannot be parsed as PDF.
        """
        if isinstance(file, str):
            with open(file, "rb") as fp:
                file = fp.read()

        try:
            from pypdf import PdfReader
            from pypdf.errors import PyPdfError
        except ImportError as e:
            raise ImportError(
                "Please install pypdf to use the PDF parser. "
                "You can install it by `pip install pypdf` (or "
                "`pip install agentscope[rag]`).",
            ) from e

        if self.include_image:
            from importlib.util import find_spec

            if find_spec("PIL") is None:
                raise ImportError(
                    "Please install pillow to extract the images of a "
                    "PDF file. You can install it by `pip install "
                    "pillow`.",
                )

        try:
            reader = PdfReader(io.BytesIO(file))
            # pypdf reads page objects and content streams lazily, so read
            # failures can also occur after the reader is constructed.
            sections: list[Section] = []
            for page_idx, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                sections.append(
                    Section(
                        content=TextBlock(text=text),
                        source=filename,
                        metadata={"page": page_idx},
                    ),
                )
                if not self.include_image:
                    continue
                for data, media_type in _page_images(page):
                    sections.append(
                        Section(
                            content=DataBlock(
                                source=Base64Source(
                                    media_type=media_type,
                                    data=base64.b64encode(data).decode(
                                        "utf-8",
                                    ),
                                ),
                                name=filename,
                            ),
                            source=filename,
                            metadata={
                                "page": page_idx,
                                "media_type": media_type,
                            },
                        ),
                    )
        except PyPdfError as e:
            raise ValueError(
                f"Failed to parse {filename!r} as PDF: {e}",
            ) from e

        return sections
