# -*- coding: utf-8 -*-
"""Tests for media encoding and download threads in async formatters."""
import base64
import tempfile
from pathlib import Path
from threading import get_ident
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import requests

from agentscope.formatter import (
    AnthropicChatFormatter,
    GeminiChatFormatter,
    MoonshotChatFormatter,
    OllamaChatFormatter,
    OpenAIChatFormatter,
)
from agentscope.formatter._formatter_base import (
    _download_as_base64,
    _read_local_file_as_base64,
)
from agentscope.message import DataBlock, URLSource, UserMsg


class _FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, content: bytes) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        """Match ``requests.Response.raise_for_status``."""


class MediaOffloadHelperTest(TestCase):
    """The helpers return base64 text for local files and remote URLs."""

    def test_reads_local_file_as_base64(self) -> None:
        """A temp file round-trips through base64 unchanged."""
        payload = b"\x00\x01binary\xffpayload"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "media.bin"
            path.write_bytes(payload)
            self.assertEqual(
                _read_local_file_as_base64(str(path)),
                base64.b64encode(payload).decode("utf-8"),
            )

    def test_downloads_remote_media_as_base64(self) -> None:
        """A download is fetched with the timeout and encoded as base64."""
        payload = b"remote-binary-payload"
        with patch.object(
            requests,
            "get",
            return_value=_FakeResponse(payload),
        ) as get:
            encoded = _download_as_base64("https://example.com/a.bin", 5)
        get.assert_called_once_with("https://example.com/a.bin", timeout=5)
        self.assertEqual(encoded, base64.b64encode(payload).decode("utf-8"))


class FormatterMediaOffloadTest(IsolatedAsyncioTestCase):
    """Verify download threads through the public formatter entry point."""

    async def test_remote_download_runs_off_event_loop(self) -> None:
        """Each formatter must fetch remote media on a worker thread."""
        loop_thread = get_ident()
        url = "https://example.com/media.bin"
        download_threads: list[int] = []

        def download(*_args: object, **_kwargs: object) -> _FakeResponse:
            download_threads.append(get_ident())
            return _FakeResponse(b"media")

        for formatter, media_type in (
            (OpenAIChatFormatter(), "audio/wav"),
            (AnthropicChatFormatter(), "image/png"),
            (GeminiChatFormatter(), "image/png"),
            (MoonshotChatFormatter(), "image/png"),
            (OllamaChatFormatter(), "image/png"),
        ):
            with self.subTest(formatter=type(formatter).__name__):
                download_threads.clear()
                source = URLSource(url=url, media_type=media_type)
                msg = UserMsg(name="user", content=[DataBlock(source=source)])
                with patch.object(requests, "get", side_effect=download):
                    await formatter.format([msg])

                self.assertEqual(len(download_threads), 1)
                self.assertNotEqual(download_threads[0], loop_thread)
