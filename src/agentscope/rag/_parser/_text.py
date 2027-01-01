# -*- coding: utf-8 -*-
"""Plain-text file parser."""
import codecs
import os

from ...message import TextBlock
from .._document import Section
from ._base import ParserBase


class TextParser(ParserBase):
    """Parser for plain-text file formats.

    Reads the entire file as text (UTF-8 by default, which also accepts
    UTF-16 files that start with a byte order mark) and returns a single
    :class:`Section`.  No internal boundaries are inferred — the file
    is treated as one unstructured blob, leaving all splitting to a
    downstream :class:`~agentscope.rag.ChunkerBase`.

    Supports a fixed set of standard text-based IANA media types
    (``text/plain``, ``text/markdown``, ``text/csv``, …).  Use
    ``TextParser.supported_media_types`` to enumerate them.
    """

    supported_media_types: list[str] = [
        "text/plain",
        "text/markdown",
        "text/csv",
        "text/tab-separated-values",
        "text/html",
        "text/x-rst",
        "application/json",
        "application/xml",
        "text/xml",
        "application/yaml",
        "application/x-yaml",
    ]
    """Standard IANA media types this parser handles."""

    @classmethod
    def supported_extensions(cls) -> list[str]:
        """Return the human-friendly text extensions.

        Override the base reverse-lookup because
        :func:`mimetypes.guess_all_extensions` returns a long tail of
        developer-tool extensions for ``text/plain`` (``.bat`` /
        ``.c`` / ``.pl`` / ``.ksh`` / …) that have no place in a KB
        file picker, and returns the empty list for
        ``application/x-yaml``.
        """
        return [
            ".csv",
            ".htm",
            ".html",
            ".json",
            ".markdown",
            ".md",
            ".rst",
            ".tsv",
            ".txt",
            ".xml",
            ".yaml",
            ".yml",
        ]

    def __init__(self, encoding: str = "utf-8") -> None:
        """Initialize the text parser.

        Args:
            encoding (`str`, defaults to ``"utf-8"``):
                The text encoding used to decode the file bytes.  With a
                UTF-8 encoding, files that start with a UTF-16 byte order
                mark are decoded as UTF-16.
        """
        self.encoding = encoding

    def _decode(self, raw: bytes, filename: str) -> str:
        """Decode file bytes, dropping a leading byte order mark.

        The mark is an encoding signature rather than content; files
        such as Excel's "CSV UTF-8" exports always start with one.  With
        a UTF-8 encoding, a UTF-16 mark also selects the decoder, as in
        Excel's "Unicode Text" exports.

        Args:
            raw (`bytes`):
                The file bytes.
            filename (`str`):
                The source filename, used in the error message.

        Returns:
            `str`:
                The decoded text without a leading ``U+FEFF``.

        Raises:
            `ValueError`: If the bytes cannot be decoded with the
                selected encoding.
        """
        encoding = self.encoding
        # An explicitly configured non-UTF-8 encoding always wins.  The
        # UTF-32 little-endian mark begins with the UTF-16 one.
        if (
            codecs.lookup(encoding).name in ("utf-8", "utf-8-sig")
            and raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE))
            and not raw.startswith(codecs.BOM_UTF32_LE)
        ):
            encoding = "utf-16"
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError as e:
            raise ValueError(
                f"Failed to decode {filename!r} as {encoding!r}: {e}",
            ) from e
        return text.removeprefix("\ufeff")

    async def parse(
        self,
        file: bytes | str,
        filename: str,
    ) -> list[Section]:
        """Read the file as text and return a single :class:`Section`.

        Args:
            file (`bytes | str`):
                The file content.  ``bytes`` is decoded with the
                configured encoding (see :meth:`__init__` for UTF-16).
                ``str`` is disambiguated at
                runtime: if it names an existing file on disk the
                file is read and decoded; otherwise it is used
                as pre-decoded text, dropping a leading byte order
                mark — letting local-mode callers skip the
                encode → decode round trip.
            filename (`str`):
                The source filename, copied verbatim into
                :attr:`Section.source`.

        Returns:
            `list[Section]`:
                Always a one-element list containing the entire file
                contents.

        Raises:
            `ValueError`: If the bytes cannot be decoded with the
                selected encoding.
        """
        if isinstance(file, str):
            if os.path.isfile(file):
                with open(file, "rb") as fp:
                    text = self._decode(fp.read(), filename)
            else:
                text = file.removeprefix("\ufeff")
        else:
            text = self._decode(file, filename)

        return [
            Section(
                content=TextBlock(text=text),
                source=filename,
                metadata={},
            ),
        ]
