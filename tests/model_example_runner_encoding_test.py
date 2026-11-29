# -*- coding: utf-8 -*-
"""Captured model-example output must survive a non-UTF-8 host locale."""
import importlib.util
import os
import tempfile
from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest import mock

_RUNNER_PATH = (
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "model_examples"
    / "run_tests.py"
)


def _load_runner() -> Any:
    """Load the example runner script as a module."""
    spec = importlib.util.spec_from_file_location(
        "_model_example_runner",
        _RUNNER_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ModelExampleRunnerEncodingTest(TestCase):
    """A UTF-8 example script keeps its output on a cp1252 host."""

    def _write_script(self, directory: str, body: str) -> Path:
        script = Path(directory) / "example.py"
        script.write_text(body, encoding="utf-8")
        return script

    def test_captured_output_survives_cp1252_host_locale(self) -> None:
        """A UTF-8 child must not crash the parent's reader thread."""
        runner = _load_runner()
        with tempfile.TemporaryDirectory() as directory:
            script = self._write_script(
                directory,
                "print('25\\u00b0C \\u4e01')",
            )
            # 丁 is E4 B8 81 in UTF-8; 0x81 is undefined in cp1252, so
            # locale decoding raises inside subprocess's reader thread.
            with mock.patch(
                "subprocess._text_encoding",
                return_value="cp1252",
            ):
                status, _, output = runner.run_script(script, 60, False)
        self.assertEqual(status, runner.PASS)
        self.assertIn("25°C 丁", output)

    def test_child_ignores_a_non_utf8_io_encoding(self) -> None:
        """The runner's own encoding setting overrides the host's."""
        runner = _load_runner()
        with tempfile.TemporaryDirectory() as directory:
            script = self._write_script(
                directory,
                "import sys\nprint(sys.stdout.encoding)",
            )
            with mock.patch.dict(
                os.environ,
                {"PYTHONIOENCODING": "cp1252"},
            ):
                status, _, output = runner.run_script(script, 60, False)
        self.assertEqual(status, runner.PASS)
        self.assertIn("utf-8", output.lower())
