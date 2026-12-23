# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for the interactive console cancellation boundary."""

import asyncio
import os
import select
import subprocess
import sys
from collections.abc import AsyncGenerator
from importlib.util import find_spec
from io import StringIO
from typing import cast
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

from rich.console import Console

from agentscope.agent import Agent
from agentscope.console import ConsoleRenderer
from agentscope.console._console import _run_reply
from agentscope.event import (
    AgentEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
)
from agentscope.message import ToolResultState, UserMsg


class _BlockingAgent:
    """Agent stub that waits until its reply consumer is cancelled."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def reply_stream(
        self,
        _inputs: object,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Wait indefinitely so the test can choose who cancels it."""
        yield ReplyStartEvent(
            session_id="s",
            reply_id="blocked",
            name="Agent",
        )
        yield RequireUserConfirmEvent(reply_id="blocked", tool_calls=[])
        self.started.set()
        await asyncio.Event().wait()


class _EventAgent:
    """Emit a scripted stream, optionally failing before the reply ends."""

    def __init__(self, events: list[AgentEvent | Exception]) -> None:
        self.events = events

    async def reply_stream(
        self,
        _inputs: object,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Emit events until the script ends or raises an exception."""
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event


class ConsoleCancellationTest(IsolatedAsyncioTestCase):
    """Check cleanup on failure without changing cancellation or HITL."""

    def setUp(self) -> None:
        """Create a real renderer with captured terminal output."""
        self.renderer = ConsoleRenderer(console=Console(file=StringIO()))
        self.pending_requests: list[
            RequireUserConfirmEvent | RequireExternalExecutionEvent
        ] = []

    async def test_run_reply_propagates_caller_cancellation(self) -> None:
        """Cancelling the console task must remain visible to its caller."""
        agent = _BlockingAgent()
        task = asyncio.create_task(
            _run_reply(
                cast(Agent, agent),
                self.renderer,
                UserMsg(name="user", content="hello"),
                self.pending_requests,
            ),
        )
        await agent.started.wait()

        task.cancel()

        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.pending_requests, [])
        self.assertIsNone(self.renderer.last_msg)
        self.assertEqual(self.renderer._active_msgs, {})

    async def test_run_reply_swallows_sigint_consumer_cancellation(
        self,
    ) -> None:
        """SIGINT still interrupts only the active reply consumer."""
        agent = _BlockingAgent()
        signal_callbacks = []
        loop = asyncio.get_running_loop()

        with (
            patch.object(
                loop,
                "add_signal_handler",
                side_effect=lambda _signal, callback: signal_callbacks.append(
                    callback,
                ),
            ),
            patch.object(loop, "remove_signal_handler"),
        ):
            task = asyncio.create_task(
                _run_reply(
                    cast(Agent, agent),
                    self.renderer,
                    UserMsg(name="user", content="hello"),
                    self.pending_requests,
                ),
            )
            await agent.started.wait()
            signal_callbacks[0]()

            self.assertIsNone(await task)
        self.assertEqual(self.pending_requests, [])
        self.assertIsNone(self.renderer.last_msg)
        self.assertEqual(self.renderer._active_msgs, {})

    async def test_failed_replies_are_released_before_reuse(self) -> None:
        """Failed streams release every participant and preserve the error."""
        failure = RuntimeError("model stream failed")
        for index in range(3):
            agent = _EventAgent(
                [
                    ReplyStartEvent(
                        session_id="s",
                        reply_id=f"leader-{index}",
                        name="Leader",
                    ),
                    ReplyStartEvent(
                        session_id="s",
                        reply_id=f"member-{index}",
                        name="Member",
                    ),
                    TextBlockStartEvent(
                        reply_id=f"member-{index}",
                        block_id="t1",
                    ),
                    TextBlockDeltaEvent(
                        reply_id=f"member-{index}",
                        block_id="t1",
                        delta="partial response",
                    ),
                    RequireExternalExecutionEvent(
                        reply_id=f"member-{index}",
                        tool_calls=[],
                    ),
                    failure,
                ],
            )
            with self.assertRaises(RuntimeError) as caught:
                await _run_reply(
                    cast(Agent, agent),
                    self.renderer,
                    UserMsg(name="user", content="hello"),
                    self.pending_requests,
                )
            self.assertIs(caught.exception, failure)
            self.assertEqual(self.pending_requests, [])
            self.assertIsNone(self.renderer.last_msg)
            self.assertEqual(self.renderer._active_msgs, {})

        agent.events = [
            ReplyStartEvent(session_id="s", reply_id="next", name="Leader"),
            ReplyEndEvent(session_id="s", reply_id="next"),
        ]
        await _run_reply(
            cast(Agent, agent),
            self.renderer,
            UserMsg(name="user", content="retry"),
            self.pending_requests,
        )
        self.assertEqual(self.renderer._active_msgs, {})
        self.assertEqual(self.renderer.last_msg.id, "next")

    async def test_failed_stream_flushes_pending_text_once(self) -> None:
        """Preserve received text even if a stream omits its end events."""
        buffer = StringIO()
        renderer = ConsoleRenderer(
            verbosity="quiet",
            console=Console(file=buffer),
        )
        failure = RuntimeError("stream failed")
        for continues in (False, True):
            agent = _EventAgent(
                [
                    TextBlockStartEvent(reply_id="r", block_id="a"),
                    TextBlockDeltaEvent(
                        reply_id="r",
                        block_id="a",
                        delta="New",
                    ),
                    TextBlockStartEvent(
                        reply_id="r",
                        block_id="b",
                        continues_text=continues,
                    ),
                    TextBlockDeltaEvent(
                        reply_id="r",
                        block_id="b",
                        delta="York",
                    ),
                    failure,
                ],
            )
            with self.assertRaises(RuntimeError) as caught:
                await _run_reply(
                    cast(Agent, agent),
                    renderer,
                    UserMsg(name="user", content="hello"),
                    self.pending_requests,
                )
            self.assertIs(caught.exception, failure)
            self.assertIsNone(renderer.last_msg)
            self.assertEqual(renderer._open_text_blocks, {})
            renderer.reset()

        renderer.render(TextBlockStartEvent(reply_id="r", block_id="a"))
        renderer.render(
            TextBlockDeltaEvent(reply_id="r", block_id="a", delta="Next"),
        )
        renderer.render(TextBlockEndEvent(reply_id="r", block_id="a"))
        self.assertEqual(buffer.getvalue(), "New\nYork\nNewYork\nNext\n")

    async def test_failed_flush_preserves_stream_error(self) -> None:
        """A broken terminal must not replace the stream exception."""
        failure = RuntimeError("stream failed")
        agent = _EventAgent(
            [
                TextBlockStartEvent(reply_id="r", block_id="a"),
                TextBlockDeltaEvent(reply_id="r", block_id="a", delta="Hi"),
                failure,
            ],
        )
        with (
            patch.object(
                self.renderer.console,
                "print",
                side_effect=[None, BrokenPipeError()],
            ),
            self.assertRaises(RuntimeError) as caught,
        ):
            await _run_reply(
                cast(Agent, agent),
                self.renderer,
                UserMsg(name="user", content="hello"),
                self.pending_requests,
            )
        self.assertIs(caught.exception, failure)
        self.assertIsNone(self.renderer.last_msg)
        self.assertEqual(self.renderer._open_text_blocks, {})
        self.assertIsNone(self.renderer._line_reply_id)

    async def test_external_execution_pause_preserves_reply(self) -> None:
        """External input pauses retain the reply and return the request."""
        pending = RequireExternalExecutionEvent(
            reply_id="external",
            tool_calls=[],
        )
        agent = _EventAgent(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id="external",
                    name="Agent",
                ),
                pending,
            ],
        )

        result = await _run_reply(
            cast(Agent, agent),
            self.renderer,
            UserMsg(name="user", content="hello"),
            self.pending_requests,
        )

        self.assertIs(result, pending)
        self.assertEqual(self.renderer.last_msg.id, "external")
        self.assertEqual(
            self.renderer._active_msgs,
            {"external": self.renderer.last_msg},
        )

    async def test_ended_reply_preserves_other_queued_requests(self) -> None:
        """Reply completion removes only that reply's pending requests."""
        first = RequireExternalExecutionEvent(reply_id="first", tool_calls=[])
        stale = RequireExternalExecutionEvent(reply_id="first", tool_calls=[])
        second = RequireUserConfirmEvent(reply_id="second", tool_calls=[])
        agent = _EventAgent(
            [
                ReplyStartEvent(session_id="s", reply_id="first", name="A"),
                ReplyStartEvent(session_id="s", reply_id="second", name="B"),
                first,
                stale,
                second,
            ],
        )
        self.assertIs(
            await _run_reply(
                cast(Agent, agent),
                self.renderer,
                UserMsg(name="user", content="hello"),
                self.pending_requests,
            ),
            first,
        )
        self.assertEqual(self.pending_requests, [stale, second])
        agent.events = [ReplyEndEvent(session_id="s", reply_id="first")]
        self.assertIs(
            await _run_reply(
                cast(Agent, agent),
                self.renderer,
                UserMsg(name="user", content="continue"),
                self.pending_requests,
            ),
            second,
        )
        self.assertEqual(self.pending_requests, [])

    async def test_hitl_keeps_pending_replies_across_streams(self) -> None:
        """A normal HITL pause retains both leader and member content."""
        pending = RequireUserConfirmEvent(reply_id="member", tool_calls=[])
        agent = _EventAgent(
            [
                ReplyStartEvent(
                    session_id="s",
                    reply_id="leader",
                    name="Leader",
                ),
                ToolResultStartEvent(
                    reply_id="leader",
                    tool_call_id="c1",
                    tool_call_name="TeamAssign",
                ),
                ReplyStartEvent(
                    session_id="s",
                    reply_id="member",
                    name="Member",
                ),
                TextBlockStartEvent(reply_id="member", block_id="t1"),
                TextBlockDeltaEvent(
                    reply_id="member",
                    block_id="t1",
                    delta="before",
                ),
                pending,
            ],
        )
        result = await _run_reply(
            cast(Agent, agent),
            self.renderer,
            UserMsg(name="user", content="hello"),
            self.pending_requests,
        )
        self.assertIs(result, pending)
        member_msg = self.renderer.last_msg
        agent.events = [
            TextBlockDeltaEvent(
                reply_id="member",
                block_id="t1",
                delta=" after",
            ),
            ReplyEndEvent(session_id="s", reply_id="member"),
            ToolResultTextDeltaEvent(
                reply_id="leader",
                tool_call_id="c1",
                delta="done",
            ),
            ToolResultEndEvent(
                reply_id="leader",
                tool_call_id="c1",
                state=ToolResultState.SUCCESS,
            ),
            ReplyEndEvent(session_id="s", reply_id="leader"),
        ]
        with patch("agentscope.message._base.logger.warning") as warning:
            result = await _run_reply(
                cast(Agent, agent),
                self.renderer,
                UserConfirmResultEvent(
                    reply_id="member",
                    confirm_results=[],
                ),
                self.pending_requests,
            )
        warning.assert_not_called()
        self.assertIsNone(result)
        self.assertEqual(member_msg.get_text_content(), "before after")
        self.assertEqual(self.renderer.last_msg.id, "leader")
        self.assertEqual(self.renderer._active_msgs, {})


@skipUnless(hasattr(os, "openpty"), "requires a pseudo-terminal")
class ConsoleReadlineTest(TestCase):
    """Check terminal input after importing the console."""

    def _enter_line(self, locale_name: str, keys: bytes) -> tuple[bytes, str]:
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)

        def read_until(marker: bytes) -> bytes:
            output = b""
            while marker not in output:
                self.assertTrue(select.select([master], [], [], 15)[0], output)
                output += os.read(master, 4096)
            return output

        script = (
            "import asyncio, agentscope.console\n"
            "line = asyncio.run(asyncio.to_thread(input, 'ready> '))\n"
            "print(ascii(line), 'DONE', sep='\\n', flush=True)"
        )
        with subprocess.Popen(
            [sys.executable, "-c", script],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            env={
                **os.environ,
                "LC_ALL": locale_name,
                "PYTHONUTF8": "1",
                "TERM": "xterm",
                "INPUTRC": os.devnull,
            },
        ) as proc:
            try:
                read_until(b"ready> ")
                os.write(master, keys + b"\r")
                output = read_until(b"DONE")
                proc.wait(timeout=15)
            finally:
                proc.kill()
        self.assertEqual(proc.returncode, 0, output)
        return output, output.splitlines()[-2].decode("ascii")

    @skipUnless(find_spec("readline"), "requires readline")
    def test_utf8_backspace(self) -> None:
        """Backspace removes one whole CJK character."""
        locales = subprocess.check_output(["locale", "-a"]).decode("ascii")
        for name in locales.splitlines():
            if name.lower().replace("-", "").endswith("utf8"):
                _, line = self._enter_line(name, "你好".encode() + b"\x7f")
                self.assertEqual(line, ascii("你"))
                return
        self.skipTest("requires a UTF-8 locale")

    def test_c_locale_echo(self) -> None:
        """A UTF-8 stdin keeps its original echo in the C locale."""
        keys = "hello你好".encode()
        echo, line = self._enter_line("C", keys)
        self.assertIn(keys, echo)
        self.assertEqual(line, ascii("hello你好"))
