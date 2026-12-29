# -*- coding: utf-8 -*-
"""Tests for splitting long replies into platform-sized messages."""

from types import SimpleNamespace
from unittest import TestCase

from agentscope.app.channel._base import ChannelBase


def _split(text: str, limit: int) -> list[str]:
    """Split ``text`` the way a channel with this message limit does."""
    channel = SimpleNamespace(
        capabilities=SimpleNamespace(max_message_length=limit),
    )
    # pylint: disable-next=protected-access
    return ChannelBase._split_long_message(channel, text)


class ChannelMessageSplitTest(TestCase):
    """A long reply stays readable after it is split."""

    def test_short_message_is_returned_unchanged(self) -> None:
        """Text within the limit, blank text included, is one part."""
        for text in ("", "hello", "```\ncode", "x" * 20):
            self.assertEqual(_split(text, 20), [text])

    def test_prefers_paragraph_then_line_then_space(self) -> None:
        """The part ends at the largest boundary that fits."""
        self.assertEqual(
            _split("one two\nthree\n\nfour five six", 20),
            ["one two\nthree", "four five six"],
        )
        self.assertEqual(
            _split("one two three\nfour five", 18),
            ["one two three", "four five"],
        )
        self.assertEqual(
            _split("see https://example.com/page now", 28),
            ["see https://example.com/page", "now"],
        )

    def test_text_without_boundary_is_cut_at_the_limit(self) -> None:
        """An unbroken run, such as Chinese text, uses the full limit."""
        self.assertEqual(_split("abcdefghij", 4), ["abcd", "efgh", "ij"])

    def test_early_boundary_does_not_waste_the_message(self) -> None:
        """A break near the start is ignored in favour of a full part."""
        self.assertEqual(
            _split("a " + "b" * 30, 20),
            ["a " + "b" * 18, "b" * 12],
        )

    def test_code_block_is_closed_and_reopened(self) -> None:
        """Every part of a split code block is a complete code block."""
        text = "Run:\n```python\n" + "print(1)\n" * 6 + "```\nDone."
        self.assertEqual(
            _split(text, 50),
            [
                "Run:\n```python\nprint(1)\nprint(1)\nprint(1)\n```",
                "```python\nprint(1)\nprint(1)\nprint(1)\n```\nDone.",
            ],
        )

    def test_code_block_moves_to_the_next_message(self) -> None:
        """A block that opens at the end is not sent empty."""
        text = "Some words here\n```py\n" + "abcdefgh\n" * 2 + "```"
        self.assertEqual(
            _split(text, 30),
            ["Some words here", "```py\nabcdefgh\nabcdefgh\n```"],
        )

    def test_literal_fence_with_suffix_is_not_closed_by_a_cut(self) -> None:
        """A cut cannot make a literal marker into the closing fence."""
        text = "```py\nxxxxx\n   ``` examples\n" + "y" * 45 + "\n```\nend"
        self.assertEqual(
            _split(text, 30),
            [
                "```py\nxxxxx\n```",
                "```py\n   ``` examples\n```",
                "```py\n" + "y" * 20 + "\n```",
                "```py\n" + "y" * 20 + "\n```",
                "```py\nyyyyy\n```\nend",
            ],
        )

    def test_long_literal_fence_line_keeps_code_fenced(self) -> None:
        """Even a literal marker with a long suffix must remain code."""
        for spaces in (12, 40):
            with self.subTest(spaces=spaces):
                code = (
                    "x\n```"
                    + " " * spaces
                    + "literal"
                    + "z" * 50
                    + "\n"
                    + "y" * 20
                )
                parts = _split(f"```py\n{code}\n```\nend", 30)
                self.assertEqual(parts[-1], "end")
                for part in parts[:-1]:
                    self.assertLessEqual(len(part), 30)
                    self.assertTrue(part.startswith("```py\n"), part)
                    self.assertTrue(part.endswith("\n```"), part)
                rejoined = "".join(part[6:-4] for part in parts[:-1])
                self.assertEqual(
                    "".join(rejoined.split()),
                    "".join(code.split()),
                )

    def test_longer_fence_keeps_its_length(self) -> None:
        """A four-backtick block may contain three backticks."""
        text = "````md\n" + "```\nabcd\n```\n" * 3 + "````"
        for part in _split(text, 36):
            self.assertTrue(part.startswith("````md\n"), part)
            self.assertTrue(part.endswith("\n````"), part)

    def test_parts_respect_the_limit_and_keep_the_words(self) -> None:
        """No part is too long or blank and no word is lost."""
        text = (
            "Intro text with a few words.\n\n"
            "```python\nfor i in range(3):\n    print(i)\n\nprint('x')\n```\n"
            "Closing words and https://example.com/a/b.\n\n"
        ) * 5
        for limit in range(12, 200, 7):
            parts = _split(text, limit)
            for part in parts:
                self.assertLessEqual(len(part), limit)
                self.assertTrue(part.strip())
            self.assertEqual(
                [w for w in "".join(parts) if w not in "`python \n"],
                [w for w in text if w not in "`python \n"],
            )
