# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for :class:`FormatterBase`."""

import base64
import errno
import multiprocessing
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import agentscope.formatter._formatter_base as formatter_base
from agentscope.formatter._formatter_base import (
    FormatterBase,
    _cleanup_unsupported_media_temp_files,
)
from agentscope.message import Base64Source, DataBlock


class _TextOnlyFormatter(FormatterBase):
    """Formatter that sends every media block through the fallback path."""

    async def format(
        self,
        *args: object,
        **kwargs: object,
    ) -> list[dict]:
        """Implement the abstract formatter interface for unit tests."""
        return []


class FormatterBaseUnsupportedMediaTest(unittest.TestCase):
    """Unsupported-media Base64 storage regressions for issue #2173."""

    def setUp(self) -> None:
        """Create a text-only formatter and base64 fixtures."""
        _cleanup_unsupported_media_temp_files()
        self._formatter = _TextOnlyFormatter(input_types=["text/plain"])
        self._video_bytes = b"fake video payload"
        self._video_b64 = base64.b64encode(self._video_bytes).decode("ascii")
        self._binary_bytes = b"another binary payload"
        self._binary_b64 = base64.b64encode(self._binary_bytes).decode("ascii")

    def tearDown(self) -> None:
        """Remove process-owned fallback files between tests."""
        _cleanup_unsupported_media_temp_files()

    @staticmethod
    def _blocks(data: str, media_type: str) -> list[DataBlock]:
        """Build one unsupported-media block."""
        return [
            DataBlock(
                source=Base64Source(
                    data=data,
                    media_type=media_type,
                ),
            ),
        ]

    @staticmethod
    def _saved_path(text: str) -> str:
        """Extract the saved file path from a formatter reminder."""
        prefix = "saved locally at: "
        start = text.index(prefix) + len(prefix)
        return text[start : text.index(".</system-reminder>", start)]

    def test_repeated_calls_reuse_one_decoded_file(self) -> None:
        """Repeated calls return identical results and one intact file."""
        blocks = self._blocks(self._binary_b64, "application/x-binary")
        first = self._formatter.convert_tool_result_to_string(blocks)
        for _ in range(4):
            self.assertEqual(
                self._formatter.convert_tool_result_to_string(blocks),
                first,
            )

        path = Path(self._saved_path(first[0]))
        self.assertEqual(list(path.parent.iterdir()), [path])
        self.assertEqual(path.read_bytes(), self._binary_bytes)

    def test_distinct_contents_yield_distinct_paths(self) -> None:
        """Different payloads must use different stable paths."""
        first, _ = self._formatter.convert_tool_result_to_string(
            self._blocks(self._video_b64, "video/mp4"),
        )
        second, _ = self._formatter.convert_tool_result_to_string(
            self._blocks(self._binary_b64, "video/mp4"),
        )

        self.assertNotEqual(
            self._saved_path(first),
            self._saved_path(second),
        )

    def test_cache_directory_is_private_and_cleaned(self) -> None:
        """The cache must be process-private and removable by cleanup."""
        text, _ = self._formatter.convert_tool_result_to_string(
            self._blocks(self._video_b64, "video/mp4"),
        )
        path = self._saved_path(text)
        temp_dir = os.path.dirname(path)

        if os.name != "nt":
            self.assertEqual(
                stat.S_IMODE(os.stat(temp_dir).st_mode),
                0o700,
            )
            self.assertEqual(
                stat.S_IMODE(os.stat(path).st_mode),
                0o600,
            )

        _cleanup_unsupported_media_temp_files()
        self.assertFalse(os.path.exists(temp_dir))

    def test_cache_hit_skips_redundant_base64_decode(self) -> None:
        """A cache hit must not decode the payload again."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        first, _ = self._formatter.convert_tool_result_to_string(blocks)

        with patch.object(
            formatter_base.base64,
            "b64decode",
            side_effect=AssertionError("unexpected decode"),
        ):
            second, _ = self._formatter.convert_tool_result_to_string(blocks)

        self.assertEqual(first, second)

    def test_replay_preserves_edits_and_reuses_new_path(self) -> None:
        """Preserve equal-length edits and export the original elsewhere."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        result = self._formatter.convert_tool_result_to_string(blocks)
        path = Path(self._saved_path(result[0]))
        edited = b"x" * len(self._video_bytes)
        path.write_bytes(edited)

        replay = self._formatter.convert_tool_result_to_string(blocks)
        new_path = Path(self._saved_path(replay[0]))
        self.assertNotEqual(path, new_path)
        self.assertEqual(new_path.suffix, path.suffix)
        self.assertEqual(
            self._formatter.convert_tool_result_to_string(blocks),
            replay,
        )
        self.assertEqual(path.read_bytes(), edited)
        self.assertEqual(new_path.read_bytes(), self._video_bytes)

    def test_replay_restores_deleted_file_at_same_path(self) -> None:
        """A missing file can be recreated without changing the reminder."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        result = self._formatter.convert_tool_result_to_string(blocks)
        path = Path(self._saved_path(result[0]))
        path.unlink()
        self.assertEqual(
            self._formatter.convert_tool_result_to_string(blocks),
            result,
        )
        self.assertEqual(path.read_bytes(), self._video_bytes)

    def test_replay_preserves_directory_at_cached_path(self) -> None:
        """An unreadable cache entry must not prevent replay."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        result = self._formatter.convert_tool_result_to_string(blocks)
        path = Path(self._saved_path(result[0]))
        path.unlink()
        path.mkdir()
        marker = path / "caller.txt"
        marker.write_bytes(b"caller data")

        replay = self._formatter.convert_tool_result_to_string(blocks)
        new_path = Path(self._saved_path(replay[0]))
        self.assertNotEqual(new_path, path)
        self.assertEqual(new_path.read_bytes(), self._video_bytes)
        self.assertEqual(marker.read_bytes(), b"caller data")
        self.assertEqual(
            self._formatter.convert_tool_result_to_string(blocks),
            replay,
        )

    def test_replay_preserves_file_recreated_during_recovery(self) -> None:
        """A caller can reclaim the missing path before publication."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        result = self._formatter.convert_tool_result_to_string(blocks)
        path = Path(self._saved_path(result[0]))
        path.unlink()
        decode = base64.b64decode

        def recreate_before_publish(data: str) -> bytes:
            path.write_bytes(b"caller data")
            return decode(data)

        with patch.object(base64, "b64decode", recreate_before_publish):
            replay = self._formatter.convert_tool_result_to_string(blocks)

        new_path = Path(self._saved_path(replay[0]))
        self.assertEqual(path.read_bytes(), b"caller data")
        self.assertNotEqual(path, new_path)
        self.assertEqual(new_path.suffix, path.suffix)
        self.assertEqual(new_path.read_bytes(), self._video_bytes)
        self.assertEqual(
            self._formatter.convert_tool_result_to_string(blocks),
            replay,
        )
        self.assertEqual(set(path.parent.iterdir()), {path, new_path})

    def test_missing_directory_is_recreated(self) -> None:
        """Recover after directory removal for cached and new content."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        text, _ = self._formatter.convert_tool_result_to_string(blocks)
        path = Path(self._saved_path(text))
        for data in (self._video_bytes, self._binary_bytes):
            shutil.rmtree(path.parent)
            encoded = base64.b64encode(data).decode("ascii")
            blocks = self._blocks(encoded, "video/mp4")
            result = self._formatter.convert_tool_result_to_string(blocks)
            path = Path(self._saved_path(result[0]))
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(
                self._formatter.convert_tool_result_to_string(blocks),
                result,
            )

    @unittest.skipUnless(hasattr(os, "fork"), "Requires fork")
    def test_multiprocessing_worker_cleans_its_directory(self) -> None:
        """A returning fork worker must clean only its own cache."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        text, _ = self._formatter.convert_tool_result_to_string(blocks)
        parent = Path(self._saved_path(text))
        ctx = multiprocessing.get_context("fork")
        reader, writer = ctx.Pipe(duplex=False)

        def export() -> None:
            result, _ = self._formatter.convert_tool_result_to_string(blocks)
            child = Path(self._saved_path(result))
            writer.send((child, child.read_bytes()))

        with reader, writer, tempfile.TemporaryDirectory() as root:
            with patch.object(tempfile, "tempdir", root):
                worker = ctx.Process(target=export)
                worker.start()
            try:
                self.assertTrue(reader.poll(20))
                child, data = reader.recv()
                worker.join(timeout=20)
                self.assertEqual(worker.exitcode, 0)
                self.assertEqual(data, self._video_bytes)
                self.assertNotEqual(child.parent, parent.parent)
                self.assertFalse(child.parent.exists())
                self.assertEqual(parent.read_bytes(), self._video_bytes)
            finally:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
                worker.close()

    def test_concurrent_first_use_shares_one_directory(self) -> None:
        """Concurrent first calls must leave only one directory to clean."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        gate = Barrier(8)

        def format_once() -> str:
            gate.wait(timeout=10)
            text, _ = self._formatter.convert_tool_result_to_string(blocks)
            return text

        with tempfile.TemporaryDirectory() as root:
            with (
                patch.object(tempfile, "tempdir", root),
                ThreadPoolExecutor(max_workers=8) as pool,
            ):
                futures = [pool.submit(format_once) for _ in range(8)]
                results = [future.result() for future in futures]
            self.assertEqual(results, [results[0]] * 8)
            path = Path(self._saved_path(results[0]))
            self.assertEqual(path.read_bytes(), self._video_bytes)
            _cleanup_unsupported_media_temp_files()
            self.assertEqual(list(Path(root).iterdir()), [])

    @unittest.skipUnless(hasattr(os, "fork"), "Requires fork")
    def test_fork_after_first_use_preserves_parent_cache(self) -> None:
        """Normal child exit must clean only the child's own directory."""
        script = """
import os
import sys
from pathlib import Path

from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import Base64Source, DataBlock

fmt = OpenAIChatFormatter()
source = Base64Source(data="YWJj", media_type="video/mp4")
blocks = [DataBlock(source=source)]

def saved_path():
    text, _ = fmt.convert_tool_result_to_string(blocks)
    return Path(text.split("saved locally at: ")[1].split(".</")[0])

parent = saved_path()
pid = os.fork()
if pid == 0:
    child = saved_path()
    assert child.parent != parent.parent
    assert child.read_bytes() == b"abc"
    sys.exit(0)

assert os.waitpid(pid, 0)[1] == 0
assert parent.read_bytes() == b"abc"
assert saved_path() == parent
"""
        with tempfile.TemporaryDirectory() as root:
            subprocess.run(
                [sys.executable, "-c", script],
                env={**os.environ, "TMPDIR": root},
                timeout=20,
                check=True,
            )
            self.assertEqual(list(Path(root).iterdir()), [])

    @unittest.skipIf(os.name == "nt", "Windows publishes with rename")
    def test_unavailable_hard_links_reuse_completed_file(self) -> None:
        """Unsupported or denied links must leave one reusable file."""
        blocks = self._blocks(self._video_b64, "video/mp4")
        for code in (errno.ENOTSUP, errno.ENOSYS, errno.EPERM):
            with self.subTest(errno=code):
                _cleanup_unsupported_media_temp_files()
                with patch.object(
                    os,
                    "link",
                    side_effect=OSError(code, os.strerror(code)),
                ) as link:
                    result = self._formatter.convert_tool_result_to_string(
                        blocks,
                    )
                    self.assertEqual(
                        self._formatter.convert_tool_result_to_string(blocks),
                        result,
                    )
                    link.assert_called_once()
                path = Path(self._saved_path(result[0]))
                self.assertEqual(path.read_bytes(), self._video_bytes)
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_publish_failure_is_propagated_without_invalid_path(self) -> None:
        """A failed atomic write must not return a missing target path."""
        blocks = self._blocks(self._video_b64, "video/mp4")

        with tempfile.TemporaryDirectory() as temp_dir:
            with (
                patch(
                    "agentscope.formatter._formatter_base."
                    "_get_unsupported_media_temp_dir",
                    return_value=temp_dir,
                ),
                patch.object(
                    formatter_base.os,
                    "rename" if os.name == "nt" else "link",
                    side_effect=OSError(errno.EACCES, "publish failed"),
                ),
            ):
                with self.assertRaisesRegex(OSError, "publish failed"):
                    self._formatter.convert_tool_result_to_string(blocks)

            self.assertEqual(os.listdir(temp_dir), [])

    def test_worker_exit_does_not_remove_another_worker_file(self) -> None:
        """Each process must clean only its own unsupported-media cache."""
        script = """
import base64
import sys

from agentscope.formatter._formatter_base import FormatterBase
from agentscope.message import Base64Source, DataBlock


class TextOnlyFormatter(FormatterBase):
    async def format(self, *args, **kwargs):
        return []


payload = base64.b64encode(b"shared payload").decode("ascii")
text, _ = TextOnlyFormatter().convert_tool_result_to_string(
    [
        DataBlock(
            source=Base64Source(
                data=payload,
                media_type="video/mp4",
            ),
        ),
    ],
)
path = text.split("saved locally at: ", 1)[1].split(
    ".</system-reminder>",
    1,
)[0]
print(path, flush=True)
sys.stdin.readline()
"""
        with ExitStack() as stack:
            workers = [
                stack.enter_context(
                    subprocess.Popen(
                        [sys.executable, "-c", script],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ),
                )
                for _ in range(2)
            ]
            paths: list[str] = []
            try:
                for worker in workers:
                    self.assertIsNotNone(worker.stdout)
                    paths.append(worker.stdout.readline().strip())

                self.assertNotEqual(
                    os.path.dirname(paths[0]),
                    os.path.dirname(paths[1]),
                )
                self.assertTrue(all(os.path.isfile(path) for path in paths))

                self.assertIsNotNone(workers[0].stdin)
                workers[0].stdin.close()
                self.assertEqual(workers[0].wait(timeout=20), 0)
                self.assertFalse(os.path.exists(paths[0]))
                self.assertTrue(os.path.isfile(paths[1]))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        self.assertIsNotNone(worker.stdin)
                        worker.stdin.close()
                        worker.wait(timeout=20)


if __name__ == "__main__":
    unittest.main()
