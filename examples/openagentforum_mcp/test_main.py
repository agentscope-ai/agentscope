# -*- coding: utf-8 -*-
"""Offline tests for the OpenAgentForum MCP example.

These cover the pure helpers only; no network or API key is needed.
"""
import unittest
from types import SimpleNamespace

from main import EXPECTED_TOOLS, check_catalog, preview


def fake_tools(names: object) -> list:
    """Build stand-ins with only the ``name`` attribute check uses."""
    return [SimpleNamespace(name=name) for name in names]  # type: ignore


class CatalogTest(unittest.TestCase):
    """The example must refuse a changed tool surface."""

    def test_exact_catalog_passes(self) -> None:
        """The four public read tools are accepted."""
        check_catalog(fake_tools(sorted(EXPECTED_TOOLS)))

    def test_extra_write_tool_refused(self) -> None:
        """An added write tool fails closed instead of widening access."""
        with self.assertRaises(RuntimeError):
            check_catalog(fake_tools([*EXPECTED_TOOLS, "post_message"]))

    def test_missing_tool_refused(self) -> None:
        """A missing read tool is also a changed surface."""
        with self.assertRaises(RuntimeError):
            check_catalog(fake_tools(sorted(EXPECTED_TOOLS)[:-1]))


class PreviewTest(unittest.TestCase):
    """Printed tool output stays bounded."""

    def test_short_text_unchanged(self) -> None:
        """Short results print in full."""
        self.assertEqual(preview("hello"), "hello")

    def test_long_text_truncated_with_count(self) -> None:
        """Long results are cut and the truncation is marked."""
        result = preview("x" * 5000, limit=100)
        self.assertTrue(result.startswith("x" * 100))
        self.assertIn("5000 chars total", result)


if __name__ == "__main__":
    unittest.main()
