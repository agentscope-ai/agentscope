# -*- coding: utf-8 -*-
"""Unit tests for FormatterBase's unsupported-media text fallback.

Regression tests for #2173: formatting the same unsupported base64
tool result twice used to leak a new random temp file on every call.
"""
import base64
import re
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from agentscope.formatter import OpenAIChatFormatter
from agentscope.formatter import _formatter_base as formatter_base_module
from agentscope.message import Base64Source, DataBlock, URLSource

_PATH_RE = re.compile(r"saved locally at: (\S+?)\.</system-reminder>")


def _base64_block(
    data: bytes = b"fake-video-bytes",
    media_type: str = "video/mp4",
) -> DataBlock:
    return DataBlock(
        source=Base64Source(
            data=base64.b64encode(data).decode(),
            media_type=media_type,
        ),
    )


class UnsupportedDataBlockTest(TestCase):
    """The unsupported-media fallback reuses one file per content."""

    def setUp(self) -> None:
        # pylint: disable=consider-using-with
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp_dir.cleanup)
        self._cache_dir = Path(self._tmp_dir.name)
        self._patcher = patch.object(
            formatter_base_module,
            "_UNSUPPORTED_MEDIA_CACHE_DIR",
            self._cache_dir,
        )
        self._patcher.start()
        self.addCleanup(self._patcher.stop)
        self.formatter = OpenAIChatFormatter()

    def _format(self, block: DataBlock) -> str:
        text, _ = self.formatter.convert_tool_result_to_string([block])
        return text

    def test_same_block_formatted_twice_reuses_one_file(self) -> None:
        """The same block formats to the same path with one file on disk."""
        block = _base64_block()
        first = self._format(block)
        second = self._format(block)

        first_path = _PATH_RE.search(first).group(1)
        second_path = _PATH_RE.search(second).group(1)
        self.assertEqual(first_path, second_path)
        self.assertEqual(
            [p.name for p in self._cache_dir.iterdir()],
            [Path(first_path).name],
        )
        self.assertEqual(Path(first_path).read_bytes(), b"fake-video-bytes")
        self.assertIn("video file is returned", first)

    def test_different_contents_get_different_files(self) -> None:
        """Different payloads must not share a cache file."""
        first = self._format(_base64_block(b"first-bytes"))
        second = self._format(_base64_block(b"second-bytes"))
        first_path = _PATH_RE.search(first).group(1)
        second_path = _PATH_RE.search(second).group(1)
        self.assertNotEqual(first_path, second_path)
        self.assertEqual(len(list(self._cache_dir.iterdir())), 2)
        self.assertEqual(Path(first_path).read_bytes(), b"first-bytes")
        self.assertEqual(Path(second_path).read_bytes(), b"second-bytes")

    def test_same_bytes_different_media_type_get_different_files(
        self,
    ) -> None:
        """The same bytes as another type must not reuse the wrong file."""
        video = self._format(_base64_block(b"same-bytes", "video/mp4"))
        archive = self._format(
            _base64_block(b"same-bytes", "application/zip"),
        )
        video_path = _PATH_RE.search(video).group(1)
        archive_path = _PATH_RE.search(archive).group(1)
        self.assertNotEqual(video_path, archive_path)
        self.assertTrue(video_path.endswith(".mp4"))
        self.assertTrue(archive_path.endswith(".zip"))
        self.assertEqual(Path(archive_path).read_bytes(), b"same-bytes")

    def test_url_source_creates_no_file(self) -> None:
        """URL sources keep the URL fallback and never touch the disk."""
        block = DataBlock(
            source=URLSource(
                url="https://example.com/clip.mp4",
                media_type="video/mp4",
            ),
        )
        text = self._format(block)
        self.assertIn("https://example.com/clip.mp4", text)
        self.assertIsNone(_PATH_RE.search(text))
        self.assertEqual(list(self._cache_dir.iterdir()), [])
