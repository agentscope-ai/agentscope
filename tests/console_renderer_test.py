# -*- coding: utf-8 -*-
"""Console renderer test cases."""
from io import StringIO
from unittest import TestCase
from unittest.mock import patch
from weakref import ref

from rich.console import Console

from agentscope.console import ConsoleRenderer
from agentscope.console._renderer import _human_size
from agentscope.event import (
    HintBlockEvent,
    ModelCallEndEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.message import ToolCallBlock, ToolCallState, ToolResultState
from agentscope.permission import PermissionBehavior, PermissionRule
from agentscope.types import ReplyFinishedReason

REPLY_ID = "reply-test"


class _RendererTestCase(TestCase):
    """Shared console renderer and event helpers."""

    def setUp(self) -> None:
        """Create a renderer that prints into a string buffer."""
        self.buffer = StringIO()
        self.renderer = ConsoleRenderer(
            console=Console(file=self.buffer, width=100, highlight=False),
        )

    def output(self) -> str:
        """The rendered terminal output so far."""
        return self.buffer.getvalue()

    def render_all(self, events: list) -> None:
        """Render the given events in order."""
        for event in events:
            self.renderer.render(event)

    @staticmethod
    def text_events(text: str, block_id: str = "t1") -> list:
        """Build start/delta/end events for a streamed text block."""
        return [
            TextBlockStartEvent(reply_id=REPLY_ID, block_id=block_id),
            *[
                TextBlockDeltaEvent(
                    reply_id=REPLY_ID,
                    block_id=block_id,
                    delta=chunk,
                )
                for chunk in (text[:3], text[3:])
            ],
            TextBlockEndEvent(reply_id=REPLY_ID, block_id=block_id),
        ]


class ConsoleRendererTest(_RendererTestCase):
    """Test cases for the console renderer."""

    def test_text_streaming(self) -> None:
        """Text deltas are printed as they arrive."""
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                *self.text_events("hello world"),
            ],
        )
        self.assertIn("Friday", self.output())
        self.assertIn("hello world", self.output())

    def test_overlapping_text_blocks_keep_line_boundary(self) -> None:
        """A second block starting before the first ends stays separate.

        Independent blocks are joined with a newline in the stored
        message, so the terminal must not print them joined; a block
        marked ``continues_text`` resumes the text verbatim and must
        not gain a separator. Ending the earlier block while the
        later one is still open must not split the later block.
        """
        for continues, expected in (
            (False, "New\nYork\n"),
            (True, "NewYork\n"),
        ):
            with self.subTest(continues_text=continues):
                buffer = StringIO()
                renderer = ConsoleRenderer(
                    verbosity="quiet",
                    console=Console(
                        file=buffer,
                        width=100,
                        highlight=False,
                    ),
                )
                for event in [
                    TextBlockStartEvent(reply_id=REPLY_ID, block_id="a"),
                    TextBlockDeltaEvent(
                        reply_id=REPLY_ID,
                        block_id="a",
                        delta="New",
                    ),
                    TextBlockStartEvent(
                        reply_id=REPLY_ID,
                        block_id="b",
                        continues_text=continues,
                    ),
                    TextBlockDeltaEvent(
                        reply_id=REPLY_ID,
                        block_id="b",
                        delta="York",
                    ),
                    TextBlockEndEvent(reply_id=REPLY_ID, block_id="a"),
                    TextBlockEndEvent(reply_id=REPLY_ID, block_id="b"),
                ]:
                    renderer.render(event)
                self.assertEqual(buffer.getvalue(), expected)
                self.assertIsNotNone(renderer.last_msg)
                self.assertEqual(
                    renderer.last_msg.get_text_content() + "\n",
                    expected,
                )

    def test_interleaved_replies_preserve_tool_results(self) -> None:
        """A member reply must not discard its leader's pending result."""
        events = [
            ReplyStartEvent(session_id="s", reply_id="leader", name="Leader"),
            ToolResultStartEvent(
                reply_id="leader",
                tool_call_id="c1",
                tool_call_name="TeamAssign",
            ),
            ReplyStartEvent(session_id="s", reply_id="member", name="Member"),
            ToolResultStartEvent(
                reply_id="member",
                tool_call_id="c1",
                tool_call_name="lookup",
            ),
            ToolResultTextDeltaEvent(
                reply_id="member",
                tool_call_id="c1",
                delta="member result",
            ),
            ToolResultTextDeltaEvent(
                reply_id="leader",
                tool_call_id="c1",
                delta="assigned result",
            ),
            ToolResultEndEvent(
                reply_id="member",
                tool_call_id="c1",
                state=ToolResultState.SUCCESS,
            ),
            ReplyEndEvent(session_id="s", reply_id="member"),
            ToolResultEndEvent(
                reply_id="leader",
                tool_call_id="c1",
                state=ToolResultState.SUCCESS,
            ),
            ReplyEndEvent(session_id="s", reply_id="leader"),
        ]
        with patch("agentscope.message._base.logger.warning") as warning:
            self.render_all(events)
        warning.assert_not_called()
        self.assertIn("✓ lookup", self.output())
        self.assertIn("member result", self.output())
        self.assertIn("✓ TeamAssign", self.output())
        self.assertIn("assigned result", self.output())
        self.assertEqual(self.renderer.last_msg.id, "leader")
        self.assertEqual(self.renderer.last_msg.name, "Leader")

    def test_repeated_reply_start_preserves_existing_content(self) -> None:
        """A resumed reply keeps text collected before an agent switch."""
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                *self.text_events("first part"),
                ReplyStartEvent(
                    session_id="s",
                    reply_id="other",
                    name="Other",
                ),
                ReplyEndEvent(session_id="s", reply_id="other"),
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                *self.text_events("second part", block_id="t2"),
            ],
        )
        self.assertEqual(
            self.renderer.last_msg.get_text_content(),
            "first part\nsecond part",
        )

    def test_completed_replies_are_not_retained(self) -> None:
        """Retain the latest reply, but release earlier completed messages."""
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                ReplyEndEvent(session_id="s", reply_id=REPLY_ID),
            ],
        )
        previous = ref(self.renderer.last_msg)
        self.assertIsNotNone(previous())
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id="next",
                    name="Friday",
                ),
                ReplyEndEvent(session_id="s", reply_id="next"),
            ],
        )
        self.assertIsNone(previous())

    def test_reset_releases_unfinished_replies(self) -> None:
        """Discard abandoned replies and allow the renderer to be reused."""
        self.renderer.verbosity = "quiet"
        messages = []
        for reply_id in (REPLY_ID, "member"):
            self.renderer.render(
                ReplyStartEvent(
                    session_id="s",
                    reply_id=reply_id,
                    name="Friday",
                ),
            )
            messages.append(ref(self.renderer.last_msg))

        self.render_all(self.text_events("partial")[:-1])
        self.render_all(self.text_events("abandoned", "other")[:-1])
        self.renderer.reset()
        self.renderer.reset()

        self.assertIsNone(self.renderer.last_msg)
        self.assertEqual([message() for message in messages], [None, None])
        self.assertEqual(self.output(), "partial\n")
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                *self.text_events("recovered"),
            ],
        )
        self.assertEqual(
            self.renderer.last_msg.get_text_content(),
            "recovered",
        )
        self.assertEqual(self.output(), "partial\nrecovered\n")

    def test_quiet_hides_everything_but_text(self) -> None:
        """Quiet verbosity only prints the streamed reply text."""
        self.renderer.verbosity = "quiet"
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                ThinkingBlockStartEvent(reply_id=REPLY_ID, block_id="th1"),
                ThinkingBlockDeltaEvent(
                    reply_id=REPLY_ID,
                    block_id="th1",
                    delta="pondering...",
                ),
                ThinkingBlockEndEvent(reply_id=REPLY_ID, block_id="th1"),
                *self.text_events("the answer"),
                ModelCallEndEvent(
                    reply_id=REPLY_ID,
                    input_tokens=10,
                    output_tokens=5,
                ),
            ],
        )
        self.assertIn("the answer", self.output())
        self.assertNotIn("Friday", self.output())
        self.assertNotIn("pondering", self.output())
        self.assertNotIn("tokens", self.output())

    def test_thinking_and_usage_in_default(self) -> None:
        """Default verbosity prints thinking and token usage."""
        self.render_all(
            [
                ThinkingBlockStartEvent(reply_id=REPLY_ID, block_id="th1"),
                ThinkingBlockDeltaEvent(
                    reply_id=REPLY_ID,
                    block_id="th1",
                    delta="pondering...",
                ),
                ThinkingBlockEndEvent(reply_id=REPLY_ID, block_id="th1"),
                ModelCallEndEvent(
                    reply_id=REPLY_ID,
                    input_tokens=10,
                    output_tokens=5,
                ),
            ],
        )
        self.assertIn("Thinking", self.output())
        self.assertIn("pondering...", self.output())
        self.assertIn("tokens: 10 in / 5 out", self.output())

    def test_tool_call_printed_whole_on_end(self) -> None:
        """Tool call arguments are buffered and pretty-printed on end."""
        self.render_all(
            [
                ToolCallStartEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    tool_call_name="get_weather",
                ),
                ToolCallDeltaEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    delta='{"city": "Hang',
                ),
                ToolCallDeltaEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    delta='zhou"}',
                ),
            ],
        )
        # Nothing printed while the arguments are still streaming
        self.assertNotIn("get_weather", self.output())

        self.renderer.render(
            ToolCallEndEvent(reply_id=REPLY_ID, tool_call_id="c1"),
        )
        self.assertIn('get_weather {"city": "Hangzhou"}', self.output())

    def test_concurrent_tool_results_do_not_interleave(self) -> None:
        """Interleaved result deltas are printed as whole blocks."""

        def result_delta(call_id: str, delta: str) -> object:
            return ToolResultTextDeltaEvent(
                reply_id=REPLY_ID,
                tool_call_id=call_id,
                delta=delta,
            )

        self.render_all(
            [
                ToolResultStartEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    tool_call_name="tool_a",
                ),
                ToolResultStartEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c2",
                    tool_call_name="tool_b",
                ),
                # Deltas of the two results interleave
                result_delta("c1", "AAA-"),
                result_delta("c2", "BBB-"),
                result_delta("c1", "aaa"),
                result_delta("c2", "bbb"),
                ToolResultEndEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    state=ToolResultState.SUCCESS,
                ),
                ToolResultEndEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c2",
                    state=ToolResultState.ERROR,
                ),
            ],
        )
        self.assertIn("AAA-aaa", self.output())
        self.assertIn("BBB-bbb", self.output())
        self.assertIn("✓ tool_a", self.output())
        self.assertIn("✗ tool_b", self.output())

    def test_tool_result_truncation(self) -> None:
        """Long tool results are truncated with a hint line."""
        self.renderer.max_tool_result_lines = 3
        self.render_all(
            [
                ToolResultStartEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    tool_call_name="Bash",
                ),
                ToolResultTextDeltaEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    delta="\n".join(f"line-{i}" for i in range(10)),
                ),
                ToolResultEndEvent(
                    reply_id=REPLY_ID,
                    tool_call_id="c1",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        self.assertIn("line-2", self.output())
        self.assertNotIn("line-3", self.output())
        self.assertIn("(+7 more lines)", self.output())

    def test_hint_block_hidden_only_in_quiet(self) -> None:
        """Hint blocks are shown by default and hidden under quiet."""
        hint = HintBlockEvent(
            reply_id=REPLY_ID,
            block_id="h1",
            source="runtime_state_injection",
            hint="<current-time>2026-08-12</current-time>",
        )
        self.renderer.verbosity = "quiet"
        self.renderer.render(hint)
        self.assertNotIn("current-time", self.output())

        self.renderer.verbosity = "default"
        self.renderer.render(hint)
        self.assertIn("hint from runtime_state_injection", self.output())
        self.assertIn("<current-time>2026-08-12</current-time>", self.output())

    def test_confirm_request_shows_suggested_rules(self) -> None:
        """The confirmation notice lists tool calls and suggested rules."""
        self.renderer.render(
            RequireUserConfirmEvent(
                reply_id=REPLY_ID,
                tool_calls=[
                    ToolCallBlock(
                        id="c1",
                        name="Bash",
                        input='{"command": "pip install requests"}',
                        state=ToolCallState.ASKING,
                        suggested_rules=[
                            PermissionRule(
                                tool_name="Bash",
                                rule_content="pip install",
                                behavior=PermissionBehavior.ALLOW,
                                source="session",
                            ),
                        ],
                    ),
                ],
            ),
        )
        self.assertIn("awaiting user confirmation", self.output())
        self.assertIn(
            'Bash {"command": "pip install requests"}',
            self.output(),
        )
        self.assertIn("suggested rule: allow Bash(pip install)", self.output())

    def test_reply_end_interrupted_and_state_reuse(self) -> None:
        """Interruption notice is printed and last_msg accumulates."""
        self.render_all(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    name="Friday",
                ),
                *self.text_events("partial answer"),
                ReplyEndEvent(
                    session_id="s",
                    reply_id=REPLY_ID,
                    finished_reason=ReplyFinishedReason.INTERRUPTED,
                ),
            ],
        )
        self.assertIn("interrupted by the user", self.output())

        msg = self.renderer.last_msg
        assert msg is not None
        self.assertEqual(msg.id, REPLY_ID)
        self.assertEqual(msg.get_text_content(), "partial answer")
        self.assertEqual(
            msg.finished_reason,
            ReplyFinishedReason.INTERRUPTED,
        )


class InterleavedTextTest(_RendererTestCase):
    """Test text ordering within and across replies."""

    def test_other_text_start_does_not_split_current_line(self) -> None:
        """A silent reply must wait for its first delta to switch lines."""
        self.renderer.verbosity = "quiet"
        start, first, last, end = self.text_events("Hello")
        self.render_all(
            [
                start,
                first,
                TextBlockStartEvent(reply_id="other", block_id="t1"),
            ],
        )
        self.assertEqual(self.output(), "Hel")
        self.render_all(
            [
                last,
                end,
                TextBlockDeltaEvent(
                    reply_id="other",
                    block_id="t1",
                    delta="World",
                ),
                TextBlockEndEvent(reply_id="other", block_id="t1"),
            ],
        )
        self.assertEqual(self.output(), "Hello\nWorld\n")

    def test_reply_heading_starts_on_its_own_line(self) -> None:
        """A visible reply heading ends the preceding streamed line."""
        self.render_all(self.text_events("Hello")[:-1])
        self.renderer.render(
            ReplyStartEvent(session_id="s", reply_id="other", name="Member"),
        )
        lines = self.output().splitlines()
        self.assertEqual(lines[0], "Hello")
        self.assertIn("Member", lines[1])

    def test_interleaved_text_streams_in_block_order(self) -> None:
        """Stream A immediately, then release B when A ends."""
        for continues, separator in ((False, "\n"), (True, "")):
            with self.subTest(continues_text=continues):
                buffer = StringIO()
                renderer = ConsoleRenderer(console=Console(file=buffer))
                start, first, last, end = self.text_events("New!", "a")
                renderer.render(start)
                renderer.render(first)
                self.assertEqual(buffer.getvalue(), "New")
                renderer.render(
                    TextBlockStartEvent(
                        reply_id=REPLY_ID,
                        block_id="b",
                        continues_text=continues,
                    ),
                )
                _, prefix, suffix, finish = self.text_events("York", "b")
                renderer.render(prefix)
                renderer.render(last)
                self.assertEqual(buffer.getvalue(), "New!")
                renderer.render(end)
                self.assertEqual(buffer.getvalue(), f"New!{separator}Yor")
                renderer.render(suffix)
                renderer.render(finish)
                expected = f"New!{separator}York"
                self.assertEqual(buffer.getvalue(), f"{expected}\n")
                self.assertEqual(
                    renderer.last_msg.get_text_content(),
                    expected,
                )

    def test_later_block_ends_first(self) -> None:
        """A completed block still waits for its predecessor."""
        start, first, last, end = self.text_events("New!", "a")
        self.render_all([start, first, *self.text_events("York", "b")])
        self.assertEqual(self.output(), "New")
        self.render_all([last, end])
        self.assertEqual(self.output(), "New!\nYork\n")

    def test_reply_end_flushes_only_its_own_pending_text(self) -> None:
        """A missing block end must not affect another reply."""
        self.renderer.verbosity = "quiet"
        self.render_all(
            [
                *self.text_events("first", "a")[:-1],
                *self.text_events("second", "b")[:-1],
                TextBlockStartEvent(reply_id="member", block_id="a"),
                TextBlockDeltaEvent(
                    reply_id="member",
                    block_id="a",
                    delta="member",
                ),
                TextBlockEndEvent(reply_id="member", block_id="a"),
            ],
        )
        self.assertEqual(self.output(), "first\nmember\n")
        self.render_all(
            [
                ReplyEndEvent(session_id="s", reply_id="member"),
                ReplyEndEvent(session_id="s", reply_id=REPLY_ID),
            ],
        )
        self.assertEqual(self.output(), "first\nmember\nsecond\n")
        previous = ref(self.renderer.last_msg.content[0])
        self.renderer.render(
            ReplyStartEvent(session_id="s", reply_id="next", name="Next"),
        )
        self.assertIsNone(previous())

    def test_other_reply_ending_does_not_split_current_line(self) -> None:
        """A paused reply can end while another reply is streaming."""
        start, first, last, end = self.text_events("hello")
        self.render_all(
            [
                TextBlockStartEvent(reply_id="other", block_id="t1"),
                start,
                first,
                TextBlockEndEvent(reply_id="other", block_id="t1"),
                ReplyEndEvent(session_id="s", reply_id="other"),
                last,
                end,
            ],
        )
        self.assertEqual(self.output(), "hello\n")


class HumanSizeTest(TestCase):
    """Tests for the console byte-size formatter."""

    def test_human_size_rounds_before_picking_the_unit(self) -> None:
        """A size that rounds to 1024 is shown in the next unit."""
        self.assertEqual(_human_size(1024 - 1), "1023B")
        self.assertEqual(_human_size(1024), "1KB")
        self.assertEqual(_human_size(1024 * 1024 - 1), "1MB")
        self.assertEqual(_human_size(1024**3 - 1), "1.0GB")
        self.assertEqual(_human_size(1024**3), "1.0GB")
