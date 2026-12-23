# -*- coding: utf-8 -*-
"""Shared model, transport and tool fixtures for realtime agent tests."""
import asyncio
from typing import Any, AsyncIterator
from unittest.async_case import IsolatedAsyncioTestCase

from agentscope.agent import RealtimeAgent
from agentscope.credential import DashScopeCredential
from agentscope.event import (
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
)
from agentscope.message import Msg, TextBlock, ToolResultBlock
from agentscope.realtime import (
    AudioFrame,
    ControlFrame,
    PlayoutPosition,
    RealtimeModelBase,
    RealtimeModelCard,
    SpeechTransition,
    TransportBase,
    VADBase,
    _events as me,
)
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import ToolBase, ToolChunk, ToolResponse

PCM_100MS = b"\x01\x00" * 2400


def _message_summary(message: Msg) -> dict[str, Any]:
    """Keep only state-machine fields relevant to realtime assertions."""
    payload = message.model_dump(mode="json")
    content = []
    for block in payload["content"]:
        summary = {
            key: block[key]
            for key in ("type", "text", "name", "input", "output", "state")
            if key in block
        }
        if block["type"] in {"tool_call", "tool_result"}:
            summary["id"] = block["id"]
        content.append(summary)
    return {
        "role": payload["role"],
        "id": payload["id"],
        "content": content,
        "usage": payload["usage"],
        "finished_reason": payload["finished_reason"],
    }


class ScriptedModel(RealtimeModelBase):
    """Plays one event script per session and records every call."""

    class Parameters(RealtimeModelBase.Parameters):
        """Test-only switch for delayed input transcription."""

        input_audio_transcription: bool = False

    type = "scripted"

    @property
    def input_transcription_enabled(self) -> bool:
        """Whether the scripted model delays user turn completion."""
        return self.parameters.input_audio_transcription

    def __init__(
        self,
        scripts: list[list[Any]],
        input_audio_transcription: bool = False,
    ) -> None:
        card = RealtimeModelCard(
            name="scripted",
            label="scripted",
            input_sample_rate=16000,
            output_sample_rate=24000,
        )
        super().__init__(
            "scripted",
            DashScopeCredential(api_key="sk-x"),
            parameters=self.Parameters(
                input_audio_transcription=input_audio_transcription,
            ),
            model_card=card,
        )
        self.scripts = scripts
        self.calls: list[str] = []
        self.sessions = 0
        self.instructions = ""
        self.supports_text_input = False
        self.connect_error: Exception | None = None
        self.push_text_error: Exception | None = None
        # Set once the agent has handled the last event of the current
        # session's script, so a test can wait for that, not a clock.
        # Tasks the agent started, such as tool runs, may still be going.
        self.played = asyncio.Event()
        self._open = asyncio.Event()
        self._requested = asyncio.Event()

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Record a session open, its instructions and the turn-detection
        request."""
        if self.connect_error is not None:
            raise self.connect_error
        self.sessions += 1
        self._open.clear()
        self.played.clear()
        self.instructions = instructions
        self.calls.append(
            f"connect(session={self.sessions},"
            f"td_off={kwargs.get('turn_detection_disabled')})",
        )

    async def close(self) -> None:
        """Record the close and release a live session."""
        self.calls.append("close")
        self._open.set()

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Play the script for the current session."""
        script = self.scripts[self.sessions - 1]
        for event in script:
            if event == "WAIT":  # the follow-up reply after a tool call
                await self._requested.wait()
                continue
            yield event
            await asyncio.sleep(0)
        # The agent asks for the next event only once it has handled the
        # previous one, so by now it has handled the whole script.
        self.played.set()
        if not script or not isinstance(script[-1], me.SessionEndedEvent):
            await self._open.wait()  # a live session stays open

    async def push_audio(self, pcm: bytes) -> None:
        """Count audio pushes."""
        self.calls.append("push_audio")

    async def push_text(self, text: str) -> None:
        """Record a text turn; the agent gates on ``supports_text_input``
        before ever calling this."""
        if self.push_text_error is not None:
            raise self.push_text_error
        self.calls.append(f"push_text({text!r})")

    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """Record exactly what the provider would receive."""
        self.calls.append(f"tool_result({block.id},{block.output!r})")

    async def commit_turn(self) -> None:
        """Record the commit."""
        self.calls.append("commit_turn")

    async def request_response(self) -> None:
        """Record the request and let a script waiting on it continue."""
        self.calls.append("request_response")
        self._requested.set()

    async def cancel_response(self) -> None:
        """Record the cancel."""
        self.calls.append("cancel")


class QueueSessionModel(ScriptedModel):
    """Keeps each session's event iterator alive on its own queue."""

    def __init__(self) -> None:
        super().__init__([])
        self.event_queues: list[asyncio.Queue[me.ModelEvent | None]] = []
        self.iterator_started: list[asyncio.Event] = []
        self.iterator_finished: list[asyncio.Event] = []

    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Open a session with a distinct event queue."""
        await super().connect(instructions, tools, **kwargs)
        self.event_queues.append(asyncio.Queue())
        self.iterator_started.append(asyncio.Event())
        self.iterator_finished.append(asyncio.Event())

    async def events(self) -> AsyncIterator[me.ModelEvent]:
        """Yield only events belonging to the current session."""
        index = self.sessions - 1
        queue = self.event_queues[index]
        self.iterator_started[index].set()
        try:
            while True:
                event = await queue.get()
                if event is None:
                    return
                yield event
        finally:
            self.iterator_finished[index].set()


class FakeTransport(TransportBase):
    """Emit ``frames`` chunks of silence and record transport calls.

    The input ends after the last frame. With ``until`` it then also
    waits for that event, so the test decides when the client leaves:
    the frames say nothing about how far the agent got, since on Windows
    a 20 ms sleep can end after a few milliseconds.
    """

    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(
        self,
        frames: int,
        until: asyncio.Event | None = None,
    ) -> None:
        self.frames = frames
        self.until = until
        self.item = ""
        self.played_at: dict[str, float | None] = {}
        self.cleared = 0
        self.started = 0
        self.closed = 0

    async def start(self) -> None:
        """Count starts; the owner is the test."""
        self.started += 1

    async def close(self) -> None:
        """Count closes."""
        self.closed += 1

    async def incoming(self) -> AsyncIterator[AudioFrame]:
        """Emit silence on a 20 ms clock, then wait for ``until``."""
        for _ in range(self.frames):
            await asyncio.sleep(0.02)
            yield AudioFrame(pcm=b"\x00" * 3200)
        if self.until is not None:
            await asyncio.wait_for(self.until.wait(), timeout=5)

    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Remember which item is playing."""
        self.item = item_id

    async def clear_audio(self) -> PlayoutPosition:
        """Count cuts and report the current playout position."""
        self.cleared += 1
        return self.playout()

    def playout(self) -> PlayoutPosition:
        """Report the current item's playback time, if it has played."""
        return PlayoutPosition(
            item_id=self.item,
            first_played_at=self.played_at.get(self.item, 1.0),
        )


class GatedTransport(FakeTransport):
    """Stays open until ``gate`` is set, then sends its control frames, so
    a test decides when the user acts instead of a clock."""

    def __init__(self, control_frames: list[ControlFrame]) -> None:
        super().__init__(frames=0)
        self.control_frames = control_frames
        self.gate = asyncio.Event()

    async def incoming(self) -> AsyncIterator[ControlFrame]:
        """Emit the control frames once the gate opens, then end."""
        await self.gate.wait()
        for frame in self.control_frames:
            yield frame


class EndOnSecondFrameVAD(VADBase):
    """Reports the user starting on the first chunk and stopping on the
    second."""

    sample_rate = 16000

    def __init__(self) -> None:
        self.seen = 0

    def push(self, pcm: bytes) -> SpeechTransition | None:
        """STARTED on the first chunk, ENDED on the second, else nothing."""
        self.seen += 1
        if self.seen == 1:
            return SpeechTransition.STARTED
        return SpeechTransition.ENDED if self.seen == 2 else None

    def reset(self) -> None:
        """Start counting again."""
        self.seen = 0


class StreamTool(ToolBase):
    """Streams two chunks, then the completed result."""

    name: str = "stream_tool"
    description: str = "streams"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Run freely."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="test",
            message="test",
        )

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Yield chunks then the final response."""
        yield ToolChunk(content=[TextBlock(text=f"{q}-a")])
        yield ToolChunk(content=[TextBlock(text=f"{q}-b")])
        yield ToolResponse(content=[TextBlock(text=f"{q}-final")])


class BlockingTool(StreamTool):
    """Wait until the test releases a tool already in progress."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, q: str, **kwargs: Any) -> Any:
        """Hold the tool result until a barge-in has completed."""
        self.started.set()
        await self.release.wait()
        yield ToolResponse(content=[TextBlock(text=f"{q}-final")])


class AskTool(StreamTool):
    """Requires user confirmation before running. Not read-only, or the
    permission engine's read-only fast path would allow it unasked."""

    name: str = "ask_tool"
    is_read_only: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Always ask."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            decision_reason="test",
            message="test",
        )


class RealtimeAgentTestCase(IsolatedAsyncioTestCase):
    """Collect summaries from a scripted realtime session."""

    async def _collect(
        self,
        agent: RealtimeAgent,
        transport: FakeTransport,
    ) -> list[tuple[str, Any]]:
        """Run the agent over *transport* and summarise the events: the
        user's transcripts and how each of the agent's replies ended."""
        summary: list[tuple[str, Any]] = []
        user_turns: set[str] = set()
        async with transport:
            async for event in agent.reply_stream(transport):
                if isinstance(event, ReplyStartEvent) and event.role == "user":
                    user_turns.add(event.reply_id)
                elif isinstance(event, TextBlockDeltaEvent):
                    if event.reply_id in user_turns:
                        summary.append(("user", event.delta))
                elif isinstance(event, ReplyEndEvent):
                    if event.reply_id not in user_turns:
                        summary.append(("reply_end", event.finished_reason))
        return summary
