# -*- coding: utf-8 -*-
"""Tests for replaying unsupported Base64 tool results."""
import base64
import json
import multiprocessing
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from agentscope.formatter import OpenAIChatFormatter
from agentscope.formatter._formatter_base import FormatterBase, _MEDIA_LOCK
from agentscope.message import Base64Source, DataBlock, HintBlock, TextBlock


class FormatterBaseUnsupportedMediaTest(unittest.TestCase):
    """Exercise the shared fallback through a text-only formatter."""

    def setUp(self) -> None:
        """Isolate each test's exported files and cache."""
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))
        self.enterContext(
            patch("agentscope.formatter._formatter_base._MEDIA_CACHE", {}),
        )
        self.formatter = OpenAIChatFormatter(input_types=["text/plain"])
        self.source = Base64Source(data="YWJj", media_type="audio/wav")
        self.block = DataBlock(source=self.source)

    def export(self) -> Path:
        """Check the full fallback and return the exported path."""
        result = self.formatter.convert_tool_result_to_string([self.block])
        prefix = "<system-reminder>A(n) audio file is returned and "
        prefix += "saved locally at: "
        suffix = ".</system-reminder>"
        path = Path(result[0].removeprefix(prefix).removesuffix(suffix))
        self.assertEqual(result, (f"{prefix}{path}{suffix}", []))
        return path

    def test_replay_reuses_file_including_edits(self) -> None:
        """Edits remain visible on replay of the same tool result."""
        path = self.export()
        self.assertEqual(path.read_bytes(), b"abc")
        path.write_bytes(b"edited")
        with patch.object(base64, "b64decode", side_effect=AssertionError):
            self.assertEqual(self.export(), path)
        self.assertEqual(path.read_bytes(), b"edited")
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_new_block_or_changed_input_gets_its_own_file(self) -> None:
        """Keep edits local to a result and detect changed source data."""
        first = self.export()
        first.write_bytes(b"edited")
        self.block = DataBlock(source=self.source)
        second = self.export()
        self.source.data = "ZGVm"
        third = self.export()
        self.assertEqual(
            [path.read_bytes() for path in (first, second, third)],
            [b"edited", b"abc", b"def"],
        )

    def test_missing_or_occupied_path_is_replaced(self) -> None:
        """Export to a fresh path and leave a replacement directory alone."""
        path = self.export()
        for occupied in (False, True):
            path.unlink()
            if occupied:
                path.mkdir()
            new_path = self.export()
            self.assertNotEqual(new_path, path)
            self.assertEqual(path.is_dir(), occupied)
            self.assertEqual(new_path.read_bytes(), b"abc")
            self.assertEqual(self.export(), new_path)
            path = new_path

    def test_concurrent_first_use_writes_one_file(self) -> None:
        """Concurrent replays must see the same complete file."""
        gate = Barrier(8)

        def replay() -> Path:
            gate.wait(timeout=10)
            return self.export()

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(replay) for _ in range(8)]
            paths = [future.result() for future in futures]
        self.assertEqual(paths, [paths[0]] * 8)
        self.assertEqual(list(self.root.iterdir()), [paths[0]])
        self.assertEqual(paths[0].read_bytes(), b"abc")

    @unittest.skipUnless(hasattr(os, "fork"), "Requires fork")
    def test_worker_file_survives_exit(self) -> None:
        """A fork worker can export under an inherited lock and exit."""
        ctx = multiprocessing.get_context("fork")
        reader, writer = ctx.Pipe(duplex=False)

        def export() -> None:
            writer.send(self.export())

        with reader, writer:
            worker = ctx.Process(target=export)
            with _MEDIA_LOCK:
                worker.start()
            try:
                self.assertTrue(reader.poll(20))
                path = reader.recv()
                worker.join(timeout=20)
                self.assertEqual(worker.exitcode, 0)
                self.assertEqual(path.read_bytes(), b"abc")
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                worker.close()


class HintContentWithSenderTest(unittest.TestCase):
    """HintBlock.source JSON may carry a sender sublabel for the model."""

    # pylint: disable=protected-access

    def test_channel_sublabel_prefixes_string_and_text_blocks(self) -> None:
        """Gateway channel source ``sublabel`` becomes ``Dana: ``."""
        source = json.dumps({"label": "channel", "sublabel": "Dana"})
        text = "Use the east hall for the meeting."
        self.assertEqual(
            FormatterBase._hint_content_with_sender(
                HintBlock(hint=text, source=source),
            ),
            f"Dana: {text}",
        )
        content = FormatterBase._hint_content_with_sender(
            HintBlock(
                hint=[
                    TextBlock(text=text),
                    TextBlock(text="Second line."),
                ],
                source=source,
            ),
        )
        self.assertIsInstance(content, list)
        self.assertEqual(content[0].text, f"Dana: {text}")
        self.assertEqual(content[1].text, "Second line.")

    def test_invalid_source_leaves_hint_unchanged(self) -> None:
        """None, empty, non-JSON, or empty sublabel add no prefix."""
        text = "Use the east hall for the meeting."
        sources = (
            None,
            "",
            "not-json",
            json.dumps({"label": "channel"}),
            json.dumps({"label": "channel", "sublabel": ""}),
            json.dumps({"label": "channel", "sublabel": "   "}),
            json.dumps(["Dana"]),
            json.dumps({"label": "channel", "sublabel": 1}),
        )
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(
                    FormatterBase._hint_content_with_sender(
                        HintBlock(hint=text, source=source),
                    ),
                    text,
                )


class FormatterBaseMediaTypeParameterTest(unittest.TestCase):
    """Media type parameters do not decide whether a block is supported."""

    def supported(
        self,
        media_type: str,
        input_types: list[str],
    ) -> DataBlock | None:
        """Return the formatter's supported copy of a block, if any."""
        formatter = OpenAIChatFormatter(input_types=input_types)
        block = DataBlock(
            source=Base64Source(data="YWJj", media_type=media_type),
        )
        return formatter._get_supported_tool_result_block(block)

    def test_exact_pattern_matches_parameterized_type(self) -> None:
        """An exact pattern matches its type when a parameter is present."""
        block = self.supported(
            "audio/L16;rate=24000",
            ["text/plain", "audio/l16"],
        )
        self.assertIsNotNone(block)
        self.assertEqual(block.source.media_type, "audio/l16;rate=24000")

    def test_exact_pattern_matches_spaced_parameter(self) -> None:
        """Whitespace before the parameter is not part of the type."""
        block = self.supported(
            "audio/wav ; codecs=1",
            ["text/plain", "audio/wav"],
        )
        self.assertIsNotNone(block)

    def test_parameter_does_not_widen_a_different_type(self) -> None:
        """Ignoring parameters still compares the base type."""
        block = self.supported(
            "audio/l16;rate=24000",
            ["text/plain", "audio/wav"],
        )
        self.assertIsNone(block)
