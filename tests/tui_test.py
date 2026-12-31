# -*- coding: utf-8 -*-
"""Tests for the optional AgentScope Textual UI."""

# Test names describe behavior; fixtures also intentionally exercise private
# widgets because the public ChatUI composes them internally.
# pylint: disable=missing-class-docstring,missing-function-docstring
# pylint: disable=protected-access
# pylint: disable=too-many-public-methods

import asyncio
from collections.abc import AsyncGenerator
import json
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch
from weakref import WeakKeyDictionary

from textual.app import App, ComposeResult
from textual.message import Message as TextualMessage
from textual.widgets import Collapsible, Input, OptionList, Static

from utils import AnyString

from agentscope.event import (
    ConfirmResult,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExternalExecutionResultEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    AssistantMsg,
    HintBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.permission import PermissionBehavior, PermissionRule
from agentscope.tool import AskUser
from agentscope.tui import ChatUI, MessagesUI
from agentscope.tui._ask_user import AskUserUI
from agentscope.tui._chat import ComposerUI, HitlUI, _ComposerTextArea
from agentscope.tui._launcher import _AgentScopeTUI, _RealtimeTUI
from agentscope.tui._messages import (
    _diff_stats,
    MessageUI,
    TextBlockUI,
    ThinkingUI,
    ToolGroupUI,
)


_conversations = WeakKeyDictionary()


async def _publish(ui: MessagesUI | ChatUI, item: Any) -> None:
    """Assemble test events outside the UI and publish the changed Msg."""
    if ui not in _conversations:
        _conversations[ui] = {msg.id: msg for msg in ui.messages}
    conversation = _conversations[ui]
    if isinstance(item, Msg):
        message = item
    else:
        message = conversation.get(item.reply_id)
        if message is None:
            name = item.name if isinstance(item, ReplyStartEvent) else "agent"
            message = AssistantMsg(name=name, content=[], id=item.reply_id)
        if not isinstance(item, ReplyStartEvent):
            message.append_event(item)
    conversation[message.id] = message
    await ui.update_message(message)


class _MessagesApp(App):
    def __init__(self, messages: list[Msg]) -> None:
        super().__init__()
        self.initial_messages = messages

    def compose(self) -> ComposeResult:
        yield MessagesUI(self.initial_messages, id="messages")


class _ChatApp(App):
    def __init__(self, messages: list[Msg] | None = None) -> None:
        super().__init__()
        self.initial_messages = messages or []

    def compose(self) -> ComposeResult:
        yield ChatUI(self.initial_messages, id="chat")


class MessagesUITest(unittest.IsolatedAsyncioTestCase):
    async def test_update_message_only_compares_the_target(self) -> None:
        history = [
            UserMsg(name="user", content="History", id=f"history-{index}")
            for index in range(100)
        ]
        active = AssistantMsg(
            name="agent",
            id="active",
            content=[TextBlock(id="text", text="First")],
        )
        app = _MessagesApp([*history, active])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            original = ui._message_uis["active"]
            comparisons = []
            equal = Msg.__eq__

            def compare(message: Msg, other: object) -> bool:
                comparisons.append(message.id)
                return equal(message, other)

            active.content[0].text = "First and second"
            with patch.object(Msg, "__eq__", compare):
                await ui.update_message(active)
            await pilot.pause()

            self.assertListEqual(comparisons, ["active"])
            self.assertIs(ui._message_uis["active"], original)
            self.assertEqual(
                original.query_one(TextBlockUI).source,
                "First and second",
            )

    async def test_streaming_delta_does_not_reorder_blocks(self) -> None:
        message = AssistantMsg(
            name="agent",
            id="reply",
            content=[
                TextBlock(id="first", text="One"),
                ThinkingBlock(id="thought", thinking="Hmm"),
                TextBlock(id="second", text="Two"),
            ],
        )
        app = _MessagesApp([message])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            widget = ui._message_uis["reply"]
            moved = []

            def move_child(child: object, **_: Any) -> None:
                moved.append(child)

            message.content[2].text = "Two and a half"
            with patch.object(MessageUI, "move_child", move_child):
                await ui.update_message(message)
            await pilot.pause()

            # Appending to a block leaves the order alone, and reordering
            # detaches and reinserts every block — so nothing may move.
            self.assertListEqual(moved, [])
            self.assertEqual(
                widget._block_uis["second"].source,
                "Two and a half",
            )

    async def test_rebuilt_tool_group_keeps_its_place(self) -> None:
        message = AssistantMsg(
            name="agent",
            id="reply",
            content=[
                TextBlock(id="before", text="Before"),
                ToolCallBlock(
                    type="tool_call",
                    id="call",
                    name="Bash",
                    input="{}",
                    state=ToolCallState.ALLOWED,
                ),
                TextBlock(id="after", text="After"),
            ],
        )
        app = _MessagesApp([message])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            widget = ui._message_uis["reply"]

            # A finished tool rebuilds the group widget, which mounts at
            # the end; it has to be moved back between the two texts.
            message.content.append(
                ToolResultBlock(
                    id="call",
                    name="Bash",
                    output="done",
                    state=ToolResultState.SUCCESS,
                ),
            )
            await ui.update_message(message)
            await pilot.pause()

            self.assertListEqual(
                [type(child).__name__ for child in widget.children],
                [
                    "Static",
                    "TextBlockUI",
                    "ToolGroupUI",
                    "TextBlockUI",
                    "Static",
                ],
            )

    async def test_mutated_snapshot_preserves_existing_widgets(self) -> None:
        message = AssistantMsg(
            name="agent",
            id="reply",
            content=[TextBlock(id="text", text="Hello")],
        )
        app = _MessagesApp([message])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            original = app.query_one(MessageUI)
            text = app.query_one(TextBlockUI)
            message.content[0].text = "Hello world"
            self.assertEqual(text.source, "Hello")

            await ui.set_messages([message])
            await pilot.pause()
            self.assertIs(app.query_one(TextBlockUI), text)
            self.assertEqual(text.source, "Hello world")

            await ui.set_messages(
                [message, UserMsg(name="user", content="Next", id="next")],
            )
            self.assertIs(ui._message_uis["reply"], original)
            self.assertIs(original.query_one(TextBlockUI), text)

            await ui.set_messages([message])
            self.assertListEqual(list(ui._message_uis), ["reply"])
            self.assertIs(app.query_one(MessageUI), original)

    async def test_snapshot_keeps_expanded_thinking_when_text_changes(
        self,
    ) -> None:
        message = AssistantMsg(
            name="agent",
            content=[
                ThinkingBlock(id="thought", thinking="Checking"),
                TextBlock(id="text", text="Answer"),
            ],
        )
        app = _MessagesApp([message])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            thinking = app.query_one(ThinkingUI)
            thinking.collapsed = False
            message.content[1].text = "A revised answer"
            await ui.set_messages([message])
            await pilot.pause()
            self.assertIs(app.query_one(ThinkingUI), thinking)
            self.assertFalse(thinking.collapsed)
            self.assertEqual(
                app.query_one(TextBlockUI).source,
                "A revised answer",
            )

    async def test_running_thinking_updates_elapsed_title(self) -> None:
        msg = AssistantMsg(
            name="agent",
            id="reply-1",
            content=[
                ThinkingBlock(
                    id="thinking-1",
                    thinking="Working",
                ),
            ],
        )
        app = _MessagesApp([msg])
        async with app.run_test() as pilot:
            thinking = app.query_one(ThinkingUI)
            thinking._update_title()
            await pilot.pause()

            self.assertTrue(str(thinking.title).startswith("◌ Thinking"))
            self.assertEqual(thinking._title.collapsed_symbol, "→")
            self.assertEqual(thinking._title.expanded_symbol, "↓")

    async def test_hint_uses_shared_disclosure_arrows(self) -> None:
        msg = AssistantMsg(
            name="agent",
            content=[HintBlock(id="hint-1", hint="Use the shared arrow")],
        )
        app = _MessagesApp([msg])
        async with app.run_test() as pilot:
            await pilot.pause()
            hint = app.query_one(".as-hint", Collapsible)

            self.assertEqual(hint._title.collapsed_symbol, "→")
            self.assertEqual(hint._title.expanded_symbol, "↓")
            self.assertEqual(hint.styles.margin.top, 0)
            self.assertEqual(hint.styles.margin.bottom, 1)

    async def test_full_snapshot_keeps_unchanged_message_widget(self) -> None:
        msg = UserMsg(name="user", content="first", id="user-1")
        app = _MessagesApp([msg])
        async with app.run_test() as pilot:
            messages_ui = app.query_one(MessagesUI)
            original = app.query_one(MessageUI)
            updated = UserMsg(name="user", content="updated", id="user-1")

            await messages_ui.set_messages([updated])
            await pilot.pause()

            self.assertIs(original, app.query_one(MessageUI))
            self.assertEqual(
                messages_ui.messages[0].get_text_content(),
                "updated",
            )
            self.assertEqual(app.query_one(TextBlockUI).source, "updated")

    async def test_interleaved_reply_events_are_isolated_by_reply_id(
        self,
    ) -> None:
        app = _MessagesApp([])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            await _publish(
                ui,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r1",
                    name="planner",
                ),
            )
            await _publish(
                ui,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r2",
                    name="executor",
                ),
            )
            await _publish(
                ui,
                TextBlockStartEvent(reply_id="r1", block_id="t1"),
            )
            await _publish(
                ui,
                TextBlockStartEvent(reply_id="r2", block_id="t2"),
            )
            await _publish(
                ui,
                TextBlockDeltaEvent(
                    reply_id="r2",
                    block_id="t2",
                    delta="execute",
                ),
            )
            await _publish(
                ui,
                TextBlockDeltaEvent(
                    reply_id="r1",
                    block_id="t1",
                    delta="plan",
                ),
            )
            await pilot.pause()

            self.assertEqual([msg.id for msg in ui.messages], ["r1", "r2"])
            self.assertEqual(ui.messages[0].get_text_content(), "plan")
            self.assertEqual(ui.messages[1].get_text_content(), "execute")

    async def test_streaming_text_updates_only_its_block(self) -> None:
        app = _MessagesApp([])
        async with app.run_test() as pilot:
            ui = app.query_one(MessagesUI)
            await _publish(
                ui,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r1",
                    name="agent",
                ),
            )
            await _publish(
                ui,
                TextBlockStartEvent(reply_id="r1", block_id="t1"),
            )
            await pilot.pause()
            message_widget = app.query_one(MessageUI)
            text_widget = app.query_one(TextBlockUI)

            await _publish(
                ui,
                TextBlockDeltaEvent(
                    reply_id="r1",
                    block_id="t1",
                    delta="hello",
                ),
            )
            await _publish(ui, TextBlockEndEvent(reply_id="r1", block_id="t1"))
            await _publish(ui, ReplyEndEvent(session_id="s", reply_id="r1"))
            await pilot.pause()

            self.assertIs(message_widget, app.query_one(MessageUI))
            self.assertIs(text_widget, app.query_one(TextBlockUI))
            self.assertEqual(ui.messages[0].get_text_content(), "hello")

    def test_diff_stats_counts_lines_starting_with_a_marker(self) -> None:
        """A removed ``---`` and an added ``++counter;`` both count."""
        diff = "--- a\n+++ b\n@@ -1 +1 @@\n----\n+++counter;\n"
        self.assertEqual(_diff_stats(diff), (1, 1))

    def test_diff_stats_skips_git_file_headers(self) -> None:
        diff = (
            "diff --git a/x b/x\n"
            "index 1234567..89abcde 100644\n"
            "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n"
        )
        self.assertEqual(_diff_stats(diff), (1, 1))

    def test_diff_stats_without_file_headers(self) -> None:
        diff = "@@ -1,2 +1,2 @@\n-old\n--- item\n+++ item\n+new\n"
        self.assertEqual(_diff_stats(diff), (2, 2))
        self.assertEqual(_diff_stats("-old\n+new\n"), (1, 1))
        self.assertEqual(_diff_stats(""), (0, 0))

    def test_diff_stats_counts_changes_across_git_files(self) -> None:
        diff = (
            "diff --git a/x b/x\n"
            "--- a/x\n+++ b/x\n@@ -1 +1 @@\n--- item\n+++ item\n"
            "diff --git a/y b/y\n"
            "--- a/y\n+++ b/y\n@@ -1 +1 @@\n-old\n+new\n"
        )
        self.assertEqual(_diff_stats(diff), (2, 2))


class ChatUITest(unittest.IsolatedAsyncioTestCase):
    async def test_submission_does_not_append_history(self) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            await pilot.press("h", "i", "enter")
            await pilot.pause()
            self.assertListEqual(list(app.query_one(ChatUI).messages), [])

    async def test_visual_layout_at_supported_terminal_sizes(self) -> None:
        finished_at = "2026-01-01T00:00:01+00:00"
        history: list[Msg] = [
            UserMsg(name="user", content="Explain the change", id="user-1"),
            AssistantMsg(
                name="agent",
                id="reply-1",
                finished_at=finished_at,
                content=[
                    ThinkingBlock(
                        id="thinking-1",
                        thinking="Check the implementation.",
                        finished_at=finished_at,
                    ),
                    TextBlock(
                        id="text-1",
                        text="## Result\n\nThe update is **ready**.",
                        finished_at=finished_at,
                    ),
                    ToolCallBlock(
                        id="edit-1",
                        name="Edit",
                        input='{"file_path": "demo.py"}',
                        state="finished",
                        finished_at=finished_at,
                    ),
                    ToolResultBlock(
                        id="edit-1",
                        name="Edit",
                        output="updated",
                        state="success",
                        metadata={"diff": "@@ -1 +1 @@\n-old\n+new\n"},
                        finished_at=finished_at,
                    ),
                ],
            ),
        ]

        for size in ((120, 40), (80, 24), (50, 20)):
            with self.subTest(size=size):
                app = _ChatApp(history)
                async with app.run_test(size=size) as pilot:
                    await pilot.pause()
                    chat = app.query_one(ChatUI)
                    composer = app.query_one(ComposerUI)
                    screenshot = app.export_screenshot(simplify=True)
                    message_uis = list(chat.query(MessageUI))
                    tool_group = chat.query_one(ToolGroupUI)
                    text_block = chat.query_one(TextBlockUI)
                    footer = chat.query_one(".as-message-footer", Static)
                    messages_ui = chat.query_one(MessagesUI)
                    editor = chat.query_one(_ComposerTextArea)

                    self.assertEqual(
                        (chat.region.width, chat.region.height),
                        size,
                    )
                    self.assertEqual(
                        message_uis[0].region.x,
                        message_uis[1].region.x,
                    )
                    self.assertEqual(
                        message_uis[0].region.x,
                        chat.content_region.x + 1,
                    )
                    self.assertLessEqual(
                        message_uis[0].region.right,
                        chat.content_region.right - 1,
                    )
                    self.assertEqual(
                        message_uis[1]
                        .query_one(".as-message-header", Static)
                        .region.x,
                        text_block.region.x,
                    )
                    self.assertEqual(
                        message_uis[1]
                        .query_one(".as-message-header", Static)
                        .styles.margin.bottom,
                        1,
                    )
                    self.assertEqual(message_uis[0].styles.margin.bottom, 0)
                    self.assertEqual(
                        len(tool_group.query(Collapsible)),
                        0,
                    )
                    self.assertEqual(tool_group.styles.margin.top, 0)
                    self.assertEqual(tool_group.styles.margin.bottom, 1)
                    self.assertIn("✓", str(tool_group.title))
                    self.assertFalse(footer.display)
                    self.assertEqual(
                        str(messages_ui.styles.scrollbar_visibility),
                        "hidden",
                    )
                    self.assertEqual(editor.styles.background.a, 0)
                    self.assertEqual(editor.region.height, 1)
                    self.assertEqual(
                        str(editor.styles.scrollbar_visibility),
                        "hidden",
                    )
                    self.assertEqual(
                        len(composer.query(".as-section-rule")),
                        2,
                    )
                    for rule in composer.query(".as-section-rule"):
                        self.assertEqual(rule.region.x, chat.region.x)
                        self.assertEqual(rule.region.width, chat.region.width)
                    self.assertEqual(
                        message_uis[0]._header_text().title.plain,
                        "user",
                    )
                    self.assertEqual(
                        message_uis[1]._header_text().title.plain,
                        "agent",
                    )
                    self.assertNotIn("YOU", screenshot)
                    self.assertNotIn("AGENT", screenshot)
                    tool_group.collapsed = False
                    await pilot.pause()
                    self.assertTrue(editor.has_focus)
                    self.assertLess(
                        tool_group.region.height,
                        chat.region.height,
                    )
                    self.assertLessEqual(composer.region.right, size[0])
                    self.assertLessEqual(composer.region.bottom, size[1])
                    self.assertEqual(len(chat.query("Button")), 0)
                    self.assertIn("<svg", screenshot)

    async def test_running_reply_keeps_composer_available(self) -> None:
        observed: list[ChatUI.Submitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.Submitted):
                observed.append(message)

        app = _ChatApp()
        async with app.run_test(message_hook=hook) as pilot:
            chat = app.query_one(ChatUI)
            await _publish(
                chat,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="running",
                    name="agent",
                ),
            )
            await pilot.pause()
            composer = app.query_one(ComposerUI)
            self.assertTrue(composer.display)
            self.assertFalse(app.query_one(_ComposerTextArea).disabled)

            app.query_one(_ComposerTextArea).focus()
            await pilot.press("h", "i", "enter")
            await pilot.pause()

            # Textual's message hook sees the same bubbling message at each
            # pump; there must still be only one logical Submitted instance.
            self.assertEqual(len({id(message) for message in observed}), 1)
            self.assertEqual(observed[-1].msg.get_text_content(), "hi")

    async def test_ctrl_c_interrupts_running_reply(self) -> None:
        observed: list[ChatUI.InterruptRequested] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.InterruptRequested):
                observed.append(message)

        app = _ChatApp()
        async with app.run_test(message_hook=hook) as pilot:
            chat = app.query_one(ChatUI)
            await _publish(
                chat,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="running",
                    name="agent",
                ),
            )
            await pilot.pause()

            hint = app.query_one("#as-composer-hint", Static)
            self.assertIn("Ctrl+C interrupt", str(hint.render()))
            app.query_one(_ComposerTextArea).focus()
            await pilot.press("ctrl+c")
            await pilot.pause()

            self.assertEqual(len({id(message) for message in observed}), 1)
            self.assertEqual(observed[-1].reply_id, "running")

    async def test_explicit_input_disable(self) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatUI)
            chat.input_enabled = False
            await pilot.pause()
            self.assertTrue(app.query_one(ComposerUI).display)
            self.assertTrue(app.query_one(_ComposerTextArea).disabled)

    async def test_input_enabled_watcher_honors_disabled_flag(self) -> None:
        class _DisabledChatApp(App):
            def __init__(self, input_enabled: bool) -> None:
                super().__init__()
                self.initial_input_enabled = input_enabled

            def compose(self) -> ComposeResult:
                yield ChatUI(
                    id="chat",
                    disabled=True,
                    input_enabled=self.initial_input_enabled,
                )

        app = _DisabledChatApp(False)
        async with app.run_test() as pilot:
            chat = app.query_one(ChatUI)
            editor = app.query_one(_ComposerTextArea)
            self.assertTrue(editor.disabled)
            chat.input_enabled = True
            await pilot.pause()
            self.assertTrue(editor.disabled)
            self.assertIn(
                "Input disabled",
                str(app.query_one("#as-composer-hint", Static).render()),
            )

        app = _DisabledChatApp(True)
        async with app.run_test() as pilot:
            chat = app.query_one(ChatUI)
            editor = app.query_one(_ComposerTextArea)
            self.assertTrue(editor.disabled)
            chat.input_enabled = False
            await pilot.pause()
            chat.input_enabled = True
            await pilot.pause()
            self.assertTrue(editor.disabled)

    async def test_shift_enter_inserts_newline_before_submit(self) -> None:
        observed: list[ChatUI.Submitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.Submitted):
                observed.append(message)

        app = _ChatApp()
        async with app.run_test(message_hook=hook) as pilot:
            editor = app.query_one(_ComposerTextArea)
            editor.focus()
            await pilot.press("a", "shift+enter", "b")
            await pilot.pause()
            self.assertEqual(editor.region.height, 2)
            await pilot.press("enter")
            await pilot.pause()

            self.assertEqual(observed[-1].msg.get_text_content(), "a\nb")

    async def test_composer_growth_stops_at_hidden_scroll_cap(self) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            editor = app.query_one(_ComposerTextArea)
            editor.focus()
            keys = ["a"]
            for _ in range(12):
                keys.extend(("shift+enter", "a"))
            await pilot.press(*keys)
            await pilot.pause()

            self.assertEqual(editor.region.height, 10)
            self.assertEqual(
                str(editor.styles.scrollbar_visibility),
                "hidden",
            )

    async def test_hitl_uses_keyboard_selection_and_restores_draft(
        self,
    ) -> None:
        observed: list[ChatUI.Confirmed] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.Confirmed):
                observed.append(message)

        app = _ChatApp()
        async with app.run_test(message_hook=hook) as pilot:
            chat = app.query_one(ChatUI)
            editor = app.query_one(_ComposerTextArea)
            editor.focus()
            await pilot.press("d", "r", "a", "f", "t")
            await _publish(
                chat,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r1",
                    name="agent",
                ),
            )
            await _publish(
                chat,
                ToolCallStartEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    tool_call_name="Edit",
                ),
            )
            await _publish(
                chat,
                ToolCallDeltaEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    delta='{"file_path": "demo.py"}',
                ),
            )
            await _publish(
                chat,
                ToolCallEndEvent(reply_id="r1", tool_call_id="c1"),
            )
            await _publish(
                chat,
                RequireUserConfirmEvent(
                    reply_id="r1",
                    tool_calls=[
                        ToolCallBlock(
                            id="c1",
                            name="Edit",
                            input='{"file_path": "demo.py"}',
                        ),
                    ],
                ),
            )
            await pilot.pause()

            self.assertFalse(app.query_one(ComposerUI).display)
            hitl = app.query_one(HitlUI)
            self.assertTrue(hitl.display)
            tool_group = app.query_one(ToolGroupUI)
            self.assertIn("[cyan]→", str(tool_group.title))
            self.assertEqual(tool_group._title.collapsed_symbol, "")
            self.assertEqual(tool_group._title.expanded_symbol, "")
            self.assertEqual(len(hitl.query(".as-section-rule")), 1)
            options = app.query_one(OptionList)
            self.assertTrue(options.has_focus)
            self.assertEqual(options.highlighted, 0)
            self.assertEqual(options.region.height, options.option_count)
            self.assertTrue(
                str(options.get_option_at_index(0).prompt).startswith("→ 1."),
            )
            await pilot.press("down")
            await pilot.pause()
            self.assertTrue(
                str(options.get_option_at_index(0).prompt).startswith("  1."),
            )
            self.assertTrue(
                str(options.get_option_at_index(1).prompt).startswith("→ 2."),
            )
            await pilot.press("enter")
            await pilot.pause()

            self.assertEqual(len({id(message) for message in observed}), 1)
            value = observed[-1].value
            self.assertIsInstance(value, UserConfirmResultEvent)
            self.assertEqual(value.reply_id, "r1")
            self.assertFalse(value.confirm_results[0].confirmed)

            self.assertTrue(app.query_one(ComposerUI).display)
            self.assertFalse(app.query_one(HitlUI).display)
            self.assertEqual(editor.text, "draft")
            self.assertTrue(editor.has_focus)

            # The same call can receive a second prompt after MCP discovery.
            first = value.confirm_results[0].tool_call
            prompt = RequireUserConfirmEvent.issue("r1", first.model_copy())
            await _publish(chat, prompt)
            await pilot.pause()
            self.assertTrue(hitl.display)
            self.assertFalse(options.disabled)
            await pilot.press("enter")
            await pilot.pause()
            second = observed[-1].value.confirm_results[0]
            self.assertEqual(
                second.request_id,
                prompt.id,
            )
            self.assertNotEqual(value.confirm_results[0].request_id, prompt.id)

    async def test_next_hitl_request_keeps_keyboard_focus(self) -> None:
        observed: list[ChatUI.Confirmed] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.Confirmed):
                observed.append(message)

        app = _ChatApp(
            [
                AssistantMsg(
                    name="agent",
                    id="reply-1",
                    content=[
                        ToolCallBlock(
                            id="call-1",
                            name="Read",
                            input="{}",
                            state="asking",
                        ),
                        ToolCallBlock(
                            id="call-2",
                            name="Bash",
                            input="{}",
                            state="asking",
                        ),
                    ],
                ),
            ],
        )
        async with app.run_test(message_hook=hook) as pilot:
            options = app.query_one(OptionList)
            self.assertTrue(options.has_focus)
            await pilot.press("enter")
            await pilot.pause()

            self.assertTrue(app.query_one(HitlUI).display)
            self.assertTrue(options.has_focus)
            self.assertEqual(options.highlighted, 0)
            self.assertIn(
                "Bash",
                str(app.query_one("#as-hitl-body", Static).render()),
            )

    async def test_reused_tool_call_id_stays_pending_in_new_reply(
        self,
    ) -> None:
        """Dismissing one reply must not hide a later call with the same
        provider-generated id."""
        first = AssistantMsg(
            name="agent",
            id="reply-1",
            content=[
                ToolCallBlock(
                    id="call-1",
                    name="Read",
                    input="{}",
                    state="asking",
                ),
            ],
        )
        app = _ChatApp([first])
        async with app.run_test() as pilot:
            await pilot.press("enter")
            await pilot.pause()

            chat = app.query_one(ChatUI)
            await chat.set_messages(
                [
                    AssistantMsg(
                        name="agent",
                        id="reply-2",
                        content=[
                            ToolCallBlock(
                                id="call-1",
                                name="Bash",
                                input="{}",
                                state="asking",
                            ),
                        ],
                    ),
                ],
            )
            await pilot.pause()

            hitl = app.query_one(HitlUI)
            self.assertTrue(hitl.display)
            self.assertFalse(app.query_one(OptionList).disabled)
            self.assertIn(
                "Bash",
                str(app.query_one("#as-hitl-body", Static).render()),
            )

    async def test_permission_rules_are_embedded_in_always_option(
        self,
    ) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            hitl = app.query_one(HitlUI)
            hitl.set_pending(
                [
                    (
                        "r1",
                        "agent",
                        ToolCallBlock(
                            id="c1",
                            name="Bash",
                            input='{"command": "git status"}',
                            state="asking",
                            suggested_rules=[
                                PermissionRule(
                                    tool_name="Bash",
                                    rule_content="git status",
                                    behavior=PermissionBehavior.ALLOW,
                                    source="tool",
                                ),
                            ],
                        ),
                        "prompt",
                    ),
                ],
            )
            await pilot.pause()

            options = app.query_one(OptionList)
            always = options.get_option_at_index(1)
            body = app.query_one("#as-hitl-body", Static)
            self.assertIn("allow Bash (git status)", str(always.prompt))
            self.assertNotIn("permission rules", str(body.render()).lower())

    async def test_external_execution_waiting_replaces_composer(self) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatUI)
            await _publish(
                chat,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r1",
                    name="agent",
                ),
            )
            await _publish(
                chat,
                ToolCallStartEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    tool_call_name="external_tool",
                ),
            )
            await _publish(
                chat,
                ToolCallEndEvent(reply_id="r1", tool_call_id="c1"),
            )
            await _publish(
                chat,
                RequireExternalExecutionEvent(
                    reply_id="r1",
                    tool_calls=[
                        ToolCallBlock(
                            id="c1",
                            name="external_tool",
                            input="{}",
                        ),
                    ],
                ),
            )
            await pilot.pause()

            self.assertFalse(app.query_one(ComposerUI).display)
            options = app.query_one(OptionList)
            self.assertEqual(options.option_count, 1)
            self.assertEqual(
                options.get_option_at_index(0).id,
                "interrupt",
            )

    async def test_ask_user_collects_schema_valid_answers(self) -> None:
        observed: list[ChatUI.ExternalExecutionSubmitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.ExternalExecutionSubmitted):
                observed.append(message)

        questions = [
            {
                "header": "Version",
                "question": "Which version should we install?",
                "context": "The current version is too old.",
                "options": [
                    {
                        "label": "Latest (Recommended)",
                        "description": "Upgrade to the supported release.",
                        "preview": "current: 4.5\nnext: 5.2",
                    },
                    {
                        "label": "Keep current",
                        "description": "Continue without the integration.",
                    },
                ],
            },
            {
                "header": "Features",
                "question": "Which features should be enabled?",
                "options": [
                    {
                        "label": "Rendering",
                        "description": "Enable the render pipeline.",
                    },
                    {
                        "label": "Export",
                        "description": "Enable file export.",
                    },
                ],
                "multi_select": True,
            },
        ]
        app = _ChatApp(
            [
                AssistantMsg(
                    name="agent",
                    id="reply",
                    content=[
                        ToolCallBlock(
                            id="ask",
                            name="AskUser",
                            input=json.dumps({"questions": questions}),
                            state="submitted",
                        ),
                    ],
                ),
            ],
        )
        async with app.run_test(message_hook=hook, size=(100, 30)) as pilot:
            ask_user = app.query_one(AskUserUI)
            options = app.query_one(".as-ask-user-options", OptionList)
            self.assertTrue(ask_user.display)
            self.assertFalse(app.query_one(ComposerUI).display)
            self.assertFalse(app.query_one(HitlUI).display)
            self.assertTrue(options.has_focus)
            self.assertIn(
                "Upgrade to the supported release.",
                str(options.get_option_at_index(0).prompt),
            )
            self.assertTrue(
                app.query_one(".as-ask-user-preview", Static).display,
            )

            await pilot.press("right")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 0)
            self.assertListEqual(observed, [])

            await pilot.press("enter")
            await pilot.pause()
            self.assertIn(
                "Enable the render pipeline.",
                str(options.get_option_at_index(0).prompt),
            )
            await pilot.press("left")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 0)
            await pilot.press("right")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 1)
            await pilot.press("enter", "down", "down", "down", "enter")
            await pilot.pause()

            unique = {id(message): message for message in observed}
            self.assertEqual(len(unique), 1)
            value = next(iter(unique.values())).value
            self.assertIsInstance(value, ExternalExecutionResultEvent)
            result = value.execution_results[0]
            self.assertEqual(
                result.metadata,
                {
                    "answers": [
                        {
                            "question": "Which version should we install?",
                            "selected": ["Latest (Recommended)"],
                            "other": None,
                        },
                        {
                            "question": "Which features should be enabled?",
                            "selected": ["Rendering"],
                            "other": None,
                        },
                    ],
                },
            )
            await AskUser().check_external_result(result)
            self.assertFalse(ask_user.display)
            self.assertTrue(app.query_one(ComposerUI).display)

    async def test_ask_user_renders_markup_literally(self) -> None:
        """Render model-generated question and context as literal text."""
        question = "[bold red]Approve[/] the deployment?"
        context = "[link=https://evil.example]Click here[/link]"
        questions = [
            {
                "header": "Approval",
                "question": question,
                "context": context,
                "options": [
                    {"label": "Yes", "description": "Proceed."},
                    {"label": "No", "description": "Cancel."},
                ],
            },
        ]
        app = _ChatApp(
            [
                AssistantMsg(
                    name="agent",
                    id="reply",
                    content=[
                        ToolCallBlock(
                            id="ask",
                            name="AskUser",
                            input=json.dumps({"questions": questions}),
                            state="submitted",
                        ),
                    ],
                ),
            ],
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            question_widget = app.query_one(".as-ask-user-question", Static)
            context_widget = app.query_one(".as-ask-user-context", Static)
            # Malformed markup used to raise MarkupError during update(), while
            # valid tags were stripped and turned into styling.
            self.assertEqual(str(question_widget.render()), question)
            self.assertEqual(str(context_widget.render()), context)

    async def test_ask_user_accepts_other_text(self) -> None:
        observed: list[ChatUI.ExternalExecutionSubmitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.ExternalExecutionSubmitted):
                observed.append(message)

        tool_call = ToolCallBlock(
            id="ask",
            name="AskUser",
            input=json.dumps(
                {
                    "questions": [
                        {
                            "header": "Approach",
                            "question": "Which approach should we use?",
                            "options": [
                                {"label": "A", "description": "First."},
                                {"label": "B", "description": "Second."},
                            ],
                        },
                    ],
                },
            ),
            state="submitted",
        )
        app = _ChatApp(
            [AssistantMsg(name="agent", id="reply", content=[tool_call])],
        )
        async with app.run_test(message_hook=hook) as pilot:
            await pilot.press("down", "down", "enter")
            await pilot.pause()
            other = app.query_one(".as-ask-user-other", Input)
            self.assertTrue(other.display)
            self.assertTrue(other.has_focus)
            await pilot.press(*"custom plan", "enter")
            await pilot.pause()

            result = observed[0].value.execution_results[0]
            self.assertEqual(
                result.metadata["answers"][0],
                {
                    "question": "Which approach should we use?",
                    "selected": [],
                    "other": "custom plan",
                },
            )
            await AskUser().check_external_result(result)

    async def test_multiselect_continue_accepts_existing_other_text(
        self,
    ) -> None:
        """A typed answer still counts when revisiting a multiselect."""
        observed: list[ChatUI.ExternalExecutionSubmitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.ExternalExecutionSubmitted):
                observed.append(message)

        questions = [
            {
                "header": "Approach",
                "question": "Which approach should we use?",
                "options": [
                    {"label": "A", "description": "First."},
                    {"label": "B", "description": "Second."},
                ],
                "multi_select": True,
            },
            {
                "header": "Version",
                "question": "Which version should we install?",
                "options": [
                    {"label": "Latest", "description": "Upgrade."},
                    {"label": "Current", "description": "Keep."},
                ],
            },
        ]
        tool_call = ToolCallBlock(
            id="ask",
            name="AskUser",
            input=json.dumps({"questions": questions}),
            state="submitted",
        )
        app = _ChatApp(
            [AssistantMsg(name="agent", id="reply", content=[tool_call])],
        )
        async with app.run_test(message_hook=hook) as pilot:
            ask_user = app.query_one(AskUserUI)
            await pilot.press("down", "down", "enter")
            await pilot.pause()
            await pilot.press(*"hybrid migration", "enter")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 1)

            await pilot.press("left")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 0)
            await pilot.press("down", "down", "down", "enter")
            await pilot.pause()
            self.assertEqual(ask_user._question_index, 1)
            self.assertListEqual(observed, [])

            await pilot.press("enter")
            await pilot.pause()

            result = observed[0].value.execution_results[0]
            self.assertEqual(
                result.metadata["answers"],
                [
                    {
                        "question": "Which approach should we use?",
                        "selected": [],
                        "other": "hybrid migration",
                    },
                    {
                        "question": "Which version should we install?",
                        "selected": ["Latest"],
                        "other": None,
                    },
                ],
            )
            await AskUser().check_external_result(result)

    async def test_reused_ask_user_id_loads_the_new_reply(self) -> None:
        """AskUser state is scoped by reply as well as tool-call id."""

        def ask(reply_id: str, question: str) -> AssistantMsg:
            return AssistantMsg(
                name="agent",
                id=reply_id,
                content=[
                    ToolCallBlock(
                        id="ask-1",
                        name="AskUser",
                        input=json.dumps(
                            {
                                "questions": [
                                    {
                                        "header": "Choice",
                                        "question": question,
                                        "options": [
                                            {
                                                "label": "A",
                                                "description": "Choose A.",
                                            },
                                            {
                                                "label": "B",
                                                "description": "Choose B.",
                                            },
                                        ],
                                    },
                                ],
                            },
                        ),
                        state="submitted",
                    ),
                ],
            )

        app = _ChatApp([ask("reply-1", "First question?")])
        async with app.run_test() as pilot:
            await pilot.press("enter")
            await pilot.pause()

            chat = app.query_one(ChatUI)
            await chat.set_messages([ask("reply-2", "Second question?")])
            await pilot.pause()

            ask_user = app.query_one(AskUserUI)
            self.assertTrue(ask_user.display)
            self.assertFalse(app.query_one(OptionList).disabled)
            self.assertIn(
                "Second question?",
                str(
                    app.query_one(
                        ".as-ask-user-question",
                        Static,
                    ).render(),
                ),
            )

    async def test_invalid_ask_user_input_returns_error_result(self) -> None:
        observed: list[ChatUI.ExternalExecutionSubmitted] = []

        def hook(message: TextualMessage) -> None:
            if isinstance(message, ChatUI.ExternalExecutionSubmitted):
                observed.append(message)

        app = _ChatApp(
            [
                AssistantMsg(
                    name="agent",
                    id="reply",
                    content=[
                        ToolCallBlock(
                            id="ask",
                            name="AskUser",
                            input=json.dumps({"questions": []}),
                            state=ToolCallState.SUBMITTED,
                        ),
                    ],
                ),
            ],
        )
        async with app.run_test(message_hook=hook) as pilot:
            await pilot.pause()

            unique = {id(message): message for message in observed}
            self.assertEqual(len(unique), 1)
            result = next(iter(unique.values())).value.execution_results[0]
            self.assertEqual(result.state, ToolResultState.ERROR)
            self.assertEqual(result.metadata, {"answers": []})
            self.assertIn("Invalid AskUser input", result.output)
            await AskUser().check_external_result(result)
            self.assertFalse(app.query_one(AskUserUI).display)
            self.assertTrue(app.query_one(ComposerUI).display)

    async def test_edit_tool_uses_authoritative_diff_stats(self) -> None:
        app = _ChatApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatUI)
            await _publish(
                chat,
                ReplyStartEvent(
                    session_id="s",
                    reply_id="r1",
                    name="agent",
                ),
            )
            await _publish(
                chat,
                ToolCallStartEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    tool_call_name="Edit",
                ),
            )
            await _publish(
                chat,
                ToolCallDeltaEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    delta='{"file_path": "demo.py"}',
                ),
            )
            await _publish(
                chat,
                ToolCallEndEvent(reply_id="r1", tool_call_id="c1"),
            )
            await _publish(
                chat,
                ToolResultStartEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    tool_call_name="Edit",
                ),
            )
            await _publish(
                chat,
                ToolResultEndEvent(
                    reply_id="r1",
                    tool_call_id="c1",
                    state=ToolResultState.SUCCESS,
                    metadata={"diff": "@@ -1 +1 @@\n-old\n+new\n"},
                ),
            )
            await pilot.pause()

            self.assertIn("+1 -1", app.query_one(ToolGroupUI).title)

    async def test_edit_shows_diff_and_read_shows_only_result(self) -> None:
        finished_at = "2026-01-01T00:00:01+00:00"
        msg = AssistantMsg(
            name="agent",
            finished_at=finished_at,
            content=[
                ToolCallBlock(
                    id="edit",
                    name="Edit",
                    input='{"file_path": "demo.py", "old_str": "old"}',
                    state="finished",
                ),
                ToolResultBlock(
                    id="edit",
                    name="Edit",
                    output="Successfully updated demo.py",
                    state=ToolResultState.SUCCESS,
                    metadata={"diff": "@@ -1 +1 @@\n-old\n+new\n"},
                ),
                ToolCallBlock(
                    id="read",
                    name="Read",
                    input='{"file_path": "demo.py"}',
                    state="finished",
                ),
                ToolResultBlock(
                    id="read",
                    name="Read",
                    output="     1\tprint('ready')",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )
        app = _MessagesApp([msg])
        async with app.run_test(size=(100, 24)) as pilot:
            app.query_one(ToolGroupUI).collapsed = False
            await pilot.pause()
            bodies = list(app.query(".as-tool-body"))
            edit_items = bodies[0].render()._renderable.renderables
            read_items = bodies[1].render()._renderable.renderables

            self.assertEqual(
                getattr(edit_items[-1], "code", ""),
                "@@ -1 +1 @@\n-old\n+new\n",
            )
            self.assertEqual(len(read_items), 1)
            self.assertEqual(
                getattr(read_items[0], "plain", ""),
                "     1\tprint('ready')",
            )
            self.assertEqual(bodies[0].styles.padding.left, 1)
            self.assertEqual(bodies[1].styles.padding.left, 1)

    async def test_tool_group_uses_worst_result_state(self) -> None:
        finished_at = "2026-01-01T00:00:01+00:00"
        msg = AssistantMsg(
            name="agent",
            finished_at=finished_at,
            content=[
                ToolCallBlock(
                    id="one",
                    name="Bash",
                    input="{}",
                    state="finished",
                ),
                ToolResultBlock(
                    id="one",
                    name="Bash",
                    output="ok",
                    state=ToolResultState.SUCCESS,
                ),
                ToolCallBlock(
                    id="two",
                    name="Bash",
                    input="{}",
                    state="finished",
                ),
                ToolResultBlock(
                    id="two",
                    name="Bash",
                    output="failed",
                    state=ToolResultState.ERROR,
                ),
            ],
        )
        app = _MessagesApp([msg])
        async with app.run_test() as pilot:
            tool_group = app.query_one(ToolGroupUI)
            self.assertIn("[red]→ ✗", str(tool_group.title))

            tool_group.collapsed = False
            await pilot.pause()
            self.assertIn("[red]↓ ✗", str(tool_group.title))


class _FakeTarget:
    def __init__(self) -> None:
        self.done = asyncio.Event()
        self.inputs: list[Any] = []

    async def reply_stream(
        self,
        inputs: Any,
    ) -> AsyncGenerator[Any, None]:
        self.inputs.append(inputs)
        yield ReplyStartEvent(
            session_id="s",
            reply_id="reply",
            name="agent",
        )
        yield TextBlockStartEvent(reply_id="reply", block_id="text")
        yield TextBlockDeltaEvent(
            reply_id="reply",
            block_id="text",
            delta="response",
        )
        yield TextBlockEndEvent(reply_id="reply", block_id="text")
        yield ReplyEndEvent(session_id="s", reply_id="reply")
        self.done.set()


class _SerialTarget:
    def __init__(self) -> None:
        self.first_started = asyncio.Event()
        self.release_first = asyncio.Event()
        self.done = asyncio.Event()
        self.inputs: list[str] = []
        self.active = 0
        self.max_active = 0

    async def reply_stream(
        self,
        inputs: Msg,
    ) -> AsyncGenerator[Any, None]:
        text = inputs.get_text_content()
        self.inputs.append(text)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        reply_id = f"reply-{len(self.inputs)}"
        try:
            yield ReplyStartEvent(
                session_id="s",
                reply_id=reply_id,
                name="agent",
            )
            if text == "first":
                self.first_started.set()
                await self.release_first.wait()
            yield ReplyEndEvent(session_id="s", reply_id=reply_id)
        finally:
            self.active -= 1
            if len(self.inputs) == 2 and self.active == 0:
                self.done.set()


class LauncherTest(unittest.IsolatedAsyncioTestCase):
    async def test_launcher_serializes_concurrent_submissions(self) -> None:
        target = _SerialTarget()
        app = _AgentScopeTUI(target, [], "user")
        async with app.run_test(size=(80, 24)) as pilot:
            app._start_stream(UserMsg(name="user", content="first"))
            await asyncio.wait_for(target.first_started.wait(), timeout=1)
            app._start_stream(UserMsg(name="user", content="second"))
            await pilot.pause()

            self.assertListEqual(target.inputs, ["first"])
            self.assertEqual(target.max_active, 1)
            self.assertListEqual(
                [
                    msg.get_text_content()
                    for msg in app.query_one(ChatUI).messages
                ],
                ["first", "", "second"],
            )

            target.release_first.set()
            await asyncio.wait_for(target.done.wait(), timeout=1)
            self.assertListEqual(target.inputs, ["first", "second"])
            self.assertEqual(target.max_active, 1)
            self.assertDictEqual(app._replies, {})

    async def test_interrupt_parked_reply_sends_event(self) -> None:
        target = _FakeTarget()
        app = _AgentScopeTUI(
            target,
            [
                AssistantMsg(
                    name="agent",
                    id="parked",
                    content=[
                        ToolCallBlock(
                            id="call",
                            name="Bash",
                            input="{}",
                            state=ToolCallState.ASKING,
                        ),
                    ],
                ),
            ],
            "user",
        )
        async with app.run_test(size=(80, 24)):
            with patch.object(app, "_start_stream") as start_stream:
                app._on_interrupt(ChatUI.InterruptRequested("parked"))

            event = start_stream.call_args.args[0]
            self.assertIsInstance(event, UserInterruptEvent)
            self.assertEqual(event.reply_id, "parked")

    async def test_tool_result_state_does_not_make_reply_parked(self) -> None:
        target = _FakeTarget()
        app = _AgentScopeTUI(
            target,
            [
                AssistantMsg(
                    name="agent",
                    id="finished-tool",
                    content=[
                        ToolResultBlock(
                            id="call",
                            name="Bash",
                            output="done",
                            state=ToolResultState.SUCCESS,
                        ),
                    ],
                ),
            ],
            "user",
        )
        async with app.run_test(size=(80, 24)):
            chat = app.query_one(ChatUI)
            self.assertFalse(chat.is_reply_parked("finished-tool"))

    async def test_launcher_forwards_submission_and_streams_reply(
        self,
    ) -> None:
        target = _FakeTarget()
        app = _AgentScopeTUI(target, [], "user")
        async with app.run_test(size=(80, 24)) as pilot:
            editor = app.query_one(_ComposerTextArea)
            editor.focus()
            await pilot.press("h", "i", "enter")
            await asyncio.wait_for(target.done.wait(), timeout=1)
            await pilot.pause()

            messages = app.query_one(ChatUI).messages
            self.assertEqual(len(messages), 2)
            self.assertEqual(messages[0].get_text_content(), "hi")
            self.assertEqual(messages[1].get_text_content(), "response")
            self.assertEqual(target.inputs[0].get_text_content(), "hi")

    async def test_launcher_forwards_ask_user_result(self) -> None:
        target = _FakeTarget()
        app = _AgentScopeTUI(target, [], "user")
        value = ExternalExecutionResultEvent(
            reply_id="reply",
            execution_results=[
                ToolResultBlock(
                    id="ask",
                    name="AskUser",
                    output="Selected A",
                    state=ToolResultState.SUCCESS,
                    metadata={
                        "answers": [
                            {
                                "question": "Which?",
                                "selected": ["A"],
                                "other": None,
                            },
                        ],
                    },
                ),
            ],
        )
        async with app.run_test(size=(80, 24)):
            app._on_external_execution_submitted(
                ChatUI.ExternalExecutionSubmitted(value),
            )
            await asyncio.wait_for(target.done.wait(), timeout=1)

            self.assertIs(target.inputs[0], value)

    def test_exit_command_quits_without_forwarding_to_target(self) -> None:
        target = _FakeTarget()
        app = _AgentScopeTUI(target, [], "user")
        event = ChatUI.Submitted(UserMsg(name="user", content="  /EXIT  "))

        with patch.object(app, "exit") as exit_app:
            app._on_submitted(event)

        exit_app.assert_called_once_with()
        self.assertEqual(target.inputs, [])
        self.assertEqual(app.BINDINGS, [])


class _FakeRealtimeAgent:
    def __init__(
        self,
        events: list[Any] | None = None,
        supports_text_input: bool = True,
    ) -> None:
        self.model = SimpleNamespace(supports_text_input=supports_text_input)
        self.events = events or []
        self.sent: list[Any] = []
        self.streamed = asyncio.Event()
        self.ended = asyncio.Event()

    async def reply_stream(self, _: Any) -> AsyncGenerator[Any, None]:
        for event in self.events:
            yield event
        self.streamed.set()
        # A voice session outlives its replies: it ends with the transport.
        await self.ended.wait()

    async def send(self, inputs: Any) -> None:
        self.sent.append(inputs)


class RealtimeLauncherTest(unittest.IsolatedAsyncioTestCase):
    async def test_voice_turns_render_without_the_audio(self) -> None:
        agent = _FakeRealtimeAgent(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id="turn",
                    name="user",
                    role="user",
                ),
                # The user's turn ends with the speech; its transcript
                # settles afterwards.
                ReplyEndEvent(session_id="s", reply_id="turn"),
                TextBlockStartEvent(reply_id="turn", block_id="heard"),
                TextBlockDeltaEvent(
                    reply_id="turn",
                    block_id="heard",
                    delta="hello",
                ),
                TextBlockEndEvent(reply_id="turn", block_id="heard"),
                ReplyStartEvent(
                    session_id="s",
                    reply_id="reply",
                    name="Friday",
                ),
                DataBlockStartEvent(
                    reply_id="reply",
                    block_id="audio",
                    media_type="audio/pcm;rate=24000",
                ),
                DataBlockDeltaEvent(
                    reply_id="reply",
                    block_id="audio",
                    media_type="audio/pcm;rate=24000",
                    data="AAAA",
                ),
                TextBlockStartEvent(reply_id="reply", block_id="spoken"),
                TextBlockDeltaEvent(
                    reply_id="reply",
                    block_id="spoken",
                    delta="hi there",
                ),
                TextBlockEndEvent(reply_id="reply", block_id="spoken"),
                DataBlockEndEvent(reply_id="reply", block_id="audio"),
                ReplyEndEvent(session_id="s", reply_id="reply"),
            ],
        )
        app = _RealtimeTUI(agent, object(), [], "user")
        async with app.run_test(size=(80, 24)) as pilot:
            # The whole stream must clear the Textual render pipeline;
            # a shared CI runner can spend over a second on a single
            # screen update, so budget generously while still catching
            # real hangs.
            await asyncio.wait_for(agent.streamed.wait(), timeout=10)
            await pilot.pause()

            self.assertListEqual(
                [msg.model_dump() for msg in app.query_one(ChatUI).messages],
                [
                    {
                        "name": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "hello",
                                "id": "heard",
                                "created_at": AnyString(),
                                "finished_at": AnyString(),
                            },
                        ],
                        "role": "user",
                        "id": "turn",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": AnyString(),
                        "finished_reason": "completed",
                        "structured_output": None,
                        "error": None,
                    },
                    {
                        "name": "Friday",
                        "content": [
                            {
                                "type": "text",
                                "text": "hi there",
                                "id": "spoken",
                                "created_at": AnyString(),
                                "finished_at": AnyString(),
                            },
                        ],
                        "role": "assistant",
                        "id": "reply",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": AnyString(),
                        "finished_reason": "completed",
                        "structured_output": None,
                        "error": None,
                    },
                ],
            )
            self.assertDictEqual(app._replies, {})

    async def test_typed_turn_is_shown_and_sent(self) -> None:
        agent = _FakeRealtimeAgent()
        app = _RealtimeTUI(agent, object(), [], "user")
        async with app.run_test(size=(80, 24)) as pilot:
            with patch.object(app, "_spawn") as spawn:
                editor = app.query_one(_ComposerTextArea)
                editor.focus()
                await pilot.press("h", "i", "enter")
            await spawn.call_args.args[0]

            expected = [
                {
                    "name": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "role": "user",
                    "id": AnyString(),
                    "metadata": {},
                    "created_at": AnyString(),
                    "usage": None,
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
            ]
            self.assertListEqual(
                [msg.model_dump() for msg in app.query_one(ChatUI).messages],
                expected,
            )
            self.assertListEqual(
                [inputs.model_dump() for inputs in agent.sent],
                expected,
            )

    async def test_failed_typed_turn_is_not_shown(self) -> None:
        agent = _FakeRealtimeAgent()
        app = _RealtimeTUI(agent, object(), [], "user")
        msg = UserMsg(name="user", content="not delivered")
        error = RuntimeError("send failed")
        with patch.object(agent, "send", side_effect=error):
            async with app.run_test(size=(80, 24)):
                with patch.object(app, "notify") as notify:
                    await app._send(msg)

                self.assertTupleEqual(app.query_one(ChatUI).messages, ())

        notify.assert_called_once_with(
            "send failed",
            title="Agent error",
            severity="error",
        )

    async def test_confirmation_and_interrupt_reach_the_agent(self) -> None:
        agent = _FakeRealtimeAgent()
        app = _RealtimeTUI(
            agent,
            object(),
            [
                AssistantMsg(
                    name="Friday",
                    id="reply",
                    metadata={"pending_confirmations": {"call": "prompt"}},
                    content=[
                        ToolCallBlock(
                            id="call",
                            name="Bash",
                            input='{"command": "ls"}',
                            state=ToolCallState.ASKING,
                        ),
                    ],
                ),
            ],
            "user",
        )
        confirmed = UserConfirmResultEvent(
            reply_id="reply",
            confirm_results=[
                ConfirmResult(
                    request_id="prompt",
                    tool_call=ToolCallBlock(
                        id="call",
                        name="Bash",
                        input='{"command": "ls"}',
                    ),
                    confirmed=True,
                ),
            ],
        )
        async with app.run_test(size=(80, 24)) as pilot:
            with patch.object(app, "_spawn") as spawn:
                app._on_confirmed(ChatUI.Confirmed(confirmed))
                app._on_interrupt(ChatUI.InterruptRequested("reply"))
            for call in spawn.call_args_list:
                await call.args[0]
            await pilot.pause()

            # The agent does not echo a confirmation, so the view applies it.
            self.assertListEqual(
                [
                    block.model_dump()
                    for block in app.query_one(ChatUI).messages[0].content
                ],
                [
                    {
                        "type": "tool_call",
                        "id": "call",
                        "name": "Bash",
                        "input": '{"command": "ls"}',
                        "state": "allowed",
                        "suggested_rules": [],
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
            )
            self.assertListEqual(
                [inputs.model_dump() for inputs in agent.sent],
                [
                    {
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "metadata": {},
                        "type": "USER_CONFIRM_RESULT",
                        "reply_id": "reply",
                        "confirm_results": [
                            {
                                "confirmed": True,
                                "tool_call": {
                                    "type": "tool_call",
                                    "id": "call",
                                    "name": "Bash",
                                    "input": '{"command": "ls"}',
                                    "state": "pending",
                                    "suggested_rules": [],
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                                "request_id": "prompt",
                                "rules": None,
                            },
                        ],
                    },
                    {
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "metadata": {},
                        "type": "USER_INTERRUPT",
                        "reply_id": "reply",
                    },
                ],
            )

    async def test_confirmation_after_the_reply_ended(self) -> None:
        # A barge-in ends the reply while its tool still waits for an answer.
        agent = _FakeRealtimeAgent(
            [
                ReplyEndEvent(
                    session_id="s",
                    reply_id="reply",
                    finished_reason="interrupted",
                ),
            ],
        )
        app = _RealtimeTUI(
            agent,
            object(),
            [
                AssistantMsg(
                    name="Friday",
                    id="reply",
                    metadata={"pending_confirmations": {"call": "prompt"}},
                    content=[
                        ToolCallBlock(
                            id="call",
                            name="Bash",
                            input='{"command": "ls"}',
                            state=ToolCallState.ASKING,
                        ),
                    ],
                ),
            ],
            "user",
        )
        async with app.run_test(size=(80, 24)) as pilot:
            await asyncio.wait_for(agent.streamed.wait(), timeout=10)
            await app._send(
                UserConfirmResultEvent(
                    reply_id="reply",
                    confirm_results=[
                        ConfirmResult(
                            request_id="prompt",
                            tool_call=ToolCallBlock(
                                id="call",
                                name="Bash",
                                input='{"command": "ls"}',
                            ),
                            confirmed=True,
                        ),
                    ],
                ),
            )
            await pilot.pause()

            self.assertListEqual(
                [msg.model_dump() for msg in app.query_one(ChatUI).messages],
                [
                    {
                        "name": "Friday",
                        "content": [
                            {
                                "type": "tool_call",
                                "id": "call",
                                "name": "Bash",
                                "input": '{"command": "ls"}',
                                "state": "allowed",
                                "suggested_rules": [],
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "role": "assistant",
                        "id": "reply",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": AnyString(),
                        "finished_reason": "interrupted",
                        "structured_output": None,
                        "error": None,
                    },
                ],
            )
            self.assertDictEqual(app._replies, {})

    async def test_composer_is_disabled_without_text_input(self) -> None:
        agent = _FakeRealtimeAgent(supports_text_input=False)
        app = _RealtimeTUI(agent, object(), [], "user")
        async with app.run_test(size=(80, 24)):
            self.assertFalse(app.query_one(ChatUI).input_enabled)
            self.assertTrue(app.query_one(_ComposerTextArea).disabled)


if __name__ == "__main__":
    unittest.main()
