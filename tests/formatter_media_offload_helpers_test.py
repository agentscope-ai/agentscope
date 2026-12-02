# -*- coding: utf-8 -*-
"""Regression tests for the formatter media-offload helpers.

The helpers stay synchronous on purpose: callers in the formatters run them
through ``asyncio.to_thread`` so a slow disk read or download never blocks the
event loop. These tests cover the helpers themselves; the per-formatter
offload tests land with each formatter's call sites.
"""
import asyncio
import base64
import tempfile
import time
from pathlib import Path
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import requests

from agentscope.formatter._formatter_base import (
    _download_as_base64,
    _read_local_file_as_base64,
)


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


class MediaOffloadHelperEventLoopTest(IsolatedAsyncioTestCase):
    """Running the helpers through ``to_thread`` leaves the loop responsive."""

    async def test_download_through_to_thread_does_not_block_loop(
        self,
    ) -> None:
        """A 200 ms download offloaded to a thread keeps the loop ticking."""

        def _blocking_get(*_args: object, **_kwargs: object) -> _FakeResponse:
            time.sleep(0.2)
            return _FakeResponse(b"payload")

        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.01)

        with patch.object(requests, "get", _blocking_get):
            beat = asyncio.create_task(heartbeat())
            await asyncio.sleep(0.02)
            baseline = ticks

            encoded = await asyncio.to_thread(
                _download_as_base64,
                "https://example.com/a.bin",
            )

            elapsed_ticks = ticks - baseline
            beat.cancel()
            await asyncio.gather(beat, return_exceptions=True)

        self.assertEqual(encoded, base64.b64encode(b"payload").decode("utf-8"))
        # 200 ms of downloading at a 10 ms tick is ~20 ticks. Anything above
        # a handful proves the loop was not stalled for the whole download.
        self.assertGreater(
            elapsed_ticks,
            5,
            "event loop was blocked while downloading remote media",
        )
