# -*- coding: utf-8 -*-
"""Realtime agent transcript timing and user turn ownership."""
# pylint: disable=protected-access
import asyncio
from itertools import count
from types import SimpleNamespace
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from realtime_agent_test_support import (
    EndOnSecondFrameVAD,
    FakeTransport,
    GatedTransport,
    ScriptedModel,
)

from agentscope.agent import RealtimeAgent
from agentscope.event import (
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
)
from agentscope.message import Usage
from agentscope.realtime import SpeechTransition, _events as me


class RealtimeAgentTranscriptionTest(IsolatedAsyncioTestCase):
    """Verify user reply boundaries around delayed transcription."""

    @staticmethod
    def _drain(agent: RealtimeAgent) -> list[tuple]:
        """Read all queued user lifecycle and text events."""
        events: list[tuple] = []
        while not agent._out.empty():
            event = agent._out.get_nowait().event
            if isinstance(event, ReplyStartEvent):
                events.append(("start", event.reply_id))
            elif isinstance(event, ReplyEndEvent):
                events.append(("end", event.reply_id))
            elif isinstance(event, TextBlockDeltaEvent):
                events.append(("text", event.reply_id, event.delta))
        return events

    def _make_agent(self, step: float = 1.0) -> RealtimeAgent:
        """Build an agent with independent, provider-transcribed user turns."""
        # Space transcripts beyond the merge window without changing asyncio.
        self.enterContext(
            patch(
                "agentscope.agent._realtime._aggregator.time",
                SimpleNamespace(monotonic=count(step=step).__next__),
            ),
        )
        return RealtimeAgent(
            "Friday",
            "be brief",
            ScriptedModel([[]], input_audio_transcription=True),
        )

    async def test_merged_transcripts_keep_a_word_boundary(self) -> None:
        """A pause inside one turn must not join adjacent words or numbers."""
        agent = self._make_agent(step=0.1)
        for item_id, text in [
            ("u1", "Lockers 10"),
            ("u2", "34 and 71 are reserved."),
        ]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=text),
            )
        self.assertEqual(
            [
                (msg.id, msg.get_text_content())
                for msg in agent.state.context
                if msg.role == "user"
            ],
            [("u1", "Lockers 10 34 and 71 are reserved.")],
        )

    async def test_text_and_usage_after_transcript_update_existing_reply(
        self,
    ) -> None:
        """Even deltas within one response can follow user transcription."""
        agent = self._make_agent()
        for event in [
            me.ResponseCreatedEvent(item_id="r1"),
            me.TranscriptDeltaEvent(item_id="r1", delta="Hello"),
            me.InputTranscriptionEvent(item_id="u1", text="Hi"),
            me.TranscriptDeltaEvent(item_id="r1", delta=" there"),
            me.ResponseDoneEvent(
                item_id="r1",
                input_tokens=7,
                output_tokens=3,
            ),
        ]:
            await agent._on_model_event(event)
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("r1", "Hello there"), ("u1", "Hi")],
        )
        self.assertEqual(
            agent.state.context[0].usage,
            Usage(input_tokens=7, output_tokens=3),
        )

    async def test_old_transcript_after_resume_does_not_end_new_turn(
        self,
    ) -> None:
        """Exercise success, failure and dropped text after a disconnect."""
        for old_event, old_text in [
            (me.InputTranscriptionEvent(item_id="u1", text="first"), "first"),
            (me.InputTranscriptionFailedEvent(item_id="u1"), None),
            (me.InputTranscriptionEvent(item_id="u1", text=""), None),
        ]:
            with self.subTest(event=old_event):
                agent = self._make_agent()
                await agent._on_model_event(
                    me.SpeechStartedEvent(item_id="u1"),
                )
                await agent._on_model_event(
                    me.SpeechEndedEvent(item_id="u1"),
                )
                _ = [
                    event
                    async for event in agent.reply_stream(FakeTransport(0))
                ]
                await agent._on_model_event(
                    me.SpeechStartedEvent(item_id="u2"),
                )
                self._drain(agent)
                await agent._on_model_event(old_event)
                old_events = self._drain(agent)
                await agent._on_model_event(
                    me.InputTranscriptionEvent(item_id="u2", text="second"),
                )
                self.assertEqual(
                    {
                        "old_events": old_events,
                        "new_events": self._drain(agent),
                        "context": [
                            (msg.id, msg.get_text_content())
                            for msg in agent.state.context
                        ],
                    },
                    {
                        "old_events": (
                            [("text", "u1", "first")] if old_text else []
                        ),
                        "new_events": [
                            ("text", "u2", "second"),
                            ("end", "u2"),
                        ],
                        "context": ([("u1", "first")] if old_text else [])
                        + [("u2", "second")],
                    },
                )

    async def test_transcripts_can_arrive_in_reverse_order(self) -> None:
        """Provider IDs disambiguate two pending turns without reconnect."""
        agent = self._make_agent()
        for item_id in ["u1", "u2"]:
            await agent._on_model_event(
                me.SpeechStartedEvent(item_id=item_id),
            )
            await agent._on_model_event(
                me.SpeechEndedEvent(item_id=item_id),
            )
        self._drain(agent)
        for item_id in ["u2", "u1"]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=item_id),
            )
        self.assertEqual(
            self._drain(agent),
            [
                ("text", "u2", "u2"),
                ("end", "u2"),
                ("text", "u1", "u1"),
                ("end", "u1"),
            ],
        )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("u2", "u2"), ("u1", "u1")],
        )

    async def test_overlapping_turns_close_on_transport_end_or_reset(
        self,
    ) -> None:
        """Close all pending replies while keeping only reusable IDs."""
        for reset in [False, True]:
            with self.subTest(reset=reset):
                agent = self._make_agent()
                for item_id in ["u1", "u2"]:
                    await agent._on_model_event(
                        me.SpeechStartedEvent(item_id=item_id),
                    )
                    await agent._on_model_event(
                        me.SpeechEndedEvent(item_id=item_id),
                    )
                self.assertEqual(
                    self._drain(agent),
                    [("start", "u1"), ("start", "u2")],
                )
                if reset:
                    agent._reset_user_turns()
                    ended = self._drain(agent)
                else:
                    ended = [
                        ("end", event.reply_id)
                        async for event in agent.reply_stream(
                            FakeTransport(0),
                        )
                        if isinstance(event, ReplyEndEvent)
                    ]
                self.assertEqual(
                    {
                        "ended": ended,
                        "pending": list(agent._pending_user_turns),
                        "open": [
                            turn.reply_id
                            for turn in agent._pending_user_turns.values()
                            if turn.open
                        ],
                    },
                    {
                        "ended": [("end", "u1"), ("end", "u2")],
                        "pending": [] if reset else ["u1", "u2"],
                        "open": [],
                    },
                )

    async def test_local_vad_turns_keep_their_generated_reply_ids(
        self,
    ) -> None:
        """Unbound local turns match settled transcripts in commit order."""
        agent = self._make_agent()
        agent._connected = True
        ids = []
        for _ in range(2):
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            ids.append(
                next(
                    event[1]
                    for event in self._drain(agent)
                    if event[0] == "start"
                ),
            )
            await agent._forward_audio(b"", SpeechTransition.ENDED)
        self._drain(agent)
        for item_id, text in [("u1", "first"), ("u2", "second")]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=text),
            )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [(ids[0], "first"), (ids[1], "second")],
        )

    async def test_provider_id_binds_to_local_turn(self) -> None:
        """Provider speech events preserve the reply opened by local VAD."""
        agent = self._make_agent()
        agent._connected = True
        await agent._forward_audio(b"", SpeechTransition.STARTED)
        reply_id = self._drain(agent)[0][1]
        for event in [
            me.SpeechStartedEvent(item_id="u1"),
            me.SpeechStartedEvent(item_id="u1"),
            me.SpeechEndedEvent(item_id="u1"),
            me.InputTranscriptionEvent(item_id="u1", text="hello"),
        ]:
            await agent._on_model_event(event)
        self.assertEqual(
            self._drain(agent),
            [("text", reply_id, "hello"), ("end", reply_id)],
        )

    async def test_unmatched_transcript_does_not_end_active_turn(self) -> None:
        """A transcript without a speech event gets an independent reply."""
        agent = self._make_agent()
        await agent._on_model_event(me.SpeechStartedEvent(item_id="u2"))
        self._drain(agent)
        for item_id in ["u1", "u2"]:
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id=item_id, text=item_id),
            )
        self.assertEqual(
            self._drain(agent),
            [
                ("start", "u1"),
                ("text", "u1", "u1"),
                ("end", "u1"),
                ("text", "u2", "u2"),
                ("end", "u2"),
            ],
        )

    async def test_model_error_clears_pending_local_turns(self) -> None:
        """A model error retires the old unbound transcript identities."""
        agent = self._make_agent()
        async with agent:
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            old_id = self._drain(agent)[0][1]
            await agent._on_model_event(
                me.ModelErrorEvent(code="failed", message="failed"),
            )
            self.assertEqual(self._drain(agent), [("end", old_id)])
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u2", text="new"),
            )
        self.assertEqual(
            [(msg.id, msg.get_text_content()) for msg in agent.state.context],
            [("u2", "new")],
        )

    async def test_transport_end_retires_unbound_local_turns(self) -> None:
        """A transcript after reconnect lands on the new turn, not the
        dead one ended by the transport teardown."""
        model = ScriptedModel([[]], input_audio_transcription=True)
        agent = RealtimeAgent(
            "Friday",
            "be brief",
            model,
            vad=EndOnSecondFrameVAD(),
        )

        async with agent:
            # Run 1: the only audio frame starts a local (unbound) user
            # turn; the transport then dies before any transcript for it
            # can settle.
            transport = FakeTransport(frames=1)
            run1: list[tuple[Any, ...]] = []
            async with transport:
                async for event in agent.reply_stream(transport):
                    if isinstance(event, ReplyStartEvent):
                        run1.append(("start", event.reply_id))
                    elif isinstance(event, ReplyEndEvent):
                        run1.append(("end", event.reply_id))
            self.assertEqual(
                [kind for kind, *_ in run1],
                ["start", "end"],
                "the dead transport must hand back the turn's end",
            )
            dead_id = run1[0][1]

            # Run 2: a fresh transport on the same model session. The
            # user starts speaking again — a new local turn opens.
            await agent._forward_audio(b"", SpeechTransition.STARTED)
            run2_start = self._drain(agent)
            self.assertEqual(run2_start, [("start", run2_start[0][1])])
            new_id = run2_start[0][1]
            self.assertNotEqual(new_id, dead_id)

            # The provider settles the new turn's transcript. It must
            # land on the new turn — not be captured by the dead one.
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u9", text="hello"),
            )
            settled = self._drain(agent)

        self.assertEqual(
            settled,
            [("text", new_id, "hello"), ("end", new_id)],
            "the transcript must attach to the new turn",
        )
        self.assertEqual(
            [
                (message.id, message.get_text_content())
                for message in agent.state.context
                if message.role == "user"
            ],
            [(new_id, "hello")],
            "context must hold the transcript under the new turn's id",
        )

    async def test_early_stream_exit_cleans_up_local_turns(self) -> None:
        """Closing or cancelling retires only unfinished local turns."""
        for exit_mode in ["close", "cancel"]:
            for committed in [False, True]:
                with self.subTest(exit_mode=exit_mode, committed=committed):
                    agent = self._make_agent()
                    async with agent:
                        await agent._forward_audio(
                            b"",
                            SpeechTransition.STARTED,
                        )
                        old_turn = agent._user_turn
                        old_id = old_turn.reply_id
                        if committed:
                            await agent._forward_audio(
                                b"",
                                SpeechTransition.ENDED,
                            )
                        tasks_before = asyncio.all_tasks()
                        stream = agent.reply_stream(GatedTransport([]))
                        first = await anext(stream)
                        self.assertEqual(
                            (first.type, first.reply_id),
                            ("REPLY_START", old_id),
                        )
                        if exit_mode == "close":
                            await stream.aclose()
                        else:
                            consumer = asyncio.create_task(anext(stream))
                            await asyncio.sleep(0)
                            consumer.cancel()
                            with self.assertRaises(asyncio.CancelledError):
                                await consumer
                        await asyncio.sleep(0)
                        self.assertEqual(
                            {
                                "transport": agent._transport,
                                "old_open": old_turn.open,
                                "pending": list(agent._pending_user_turns),
                                "events": self._drain(agent),
                                "tasks": asyncio.all_tasks() - tasks_before,
                            },
                            {
                                "transport": None,
                                "old_open": False,
                                "pending": [old_id] if committed else [],
                                "events": [("end", old_id)],
                                "tasks": set(),
                            },
                        )
                        await agent._forward_audio(
                            b"",
                            SpeechTransition.STARTED,
                        )
                        new_id = self._drain(agent)[0][1]
                        self.assertNotEqual(new_id, old_id)
                        resumed = agent.reply_stream(GatedTransport([]))
                        if committed:
                            await agent._on_model_event(
                                me.InputTranscriptionEvent(
                                    item_id="u1",
                                    text="first",
                                ),
                            )
                            self.assertEqual(
                                self._drain(agent),
                                [("text", old_id, "first")],
                            )
                            self.assertTrue(agent._user_turn.open)
                        await agent._on_model_event(
                            me.InputTranscriptionEvent(
                                item_id="u2",
                                text="second",
                            ),
                        )
                        try:
                            events = []
                            for _ in range(4):
                                event = await asyncio.wait_for(
                                    anext(resumed),
                                    timeout=1,
                                )
                                events.append((event.type, event.reply_id))
                        finally:
                            await resumed.aclose()
                        self.assertEqual(
                            {
                                "events": events,
                                "context": [
                                    (msg.id, msg.get_text_content())
                                    for msg in agent.state.context
                                ],
                            },
                            {
                                "events": [
                                    ("TEXT_BLOCK_START", new_id),
                                    ("TEXT_BLOCK_DELTA", new_id),
                                    ("TEXT_BLOCK_END", new_id),
                                    ("REPLY_END", new_id),
                                ],
                                "context": (
                                    [(old_id, "first")] if committed else []
                                )
                                + [(new_id, "second")],
                            },
                        )

    async def test_transport_end_keeps_committed_local_turns(self) -> None:
        """A late local transcription must not settle the resumed turn."""
        for old_event, old_context in [
            (me.InputTranscriptionEvent(item_id="u1", text="first"), True),
            (me.InputTranscriptionFailedEvent(item_id="u1"), False),
            (me.InputTranscriptionEvent(item_id="u1", text=""), False),
        ]:
            with self.subTest(event=old_event):
                agent = self._make_agent()
                async with agent:
                    await agent._forward_audio(b"", SpeechTransition.STARTED)
                    old_id = self._drain(agent)[0][1]
                    await agent._forward_audio(b"", SpeechTransition.ENDED)
                    self.assertIn("commit_turn", agent.model.calls)

                    ended = [
                        (event.type, event.reply_id)
                        async for event in agent.reply_stream(FakeTransport(0))
                    ]
                    self.assertEqual(ended, [("REPLY_END", old_id)])

                    await agent._forward_audio(b"", SpeechTransition.STARTED)
                    new_id = self._drain(agent)[0][1]
                    await agent._on_model_event(old_event)
                    self.assertEqual(
                        {
                            "events": self._drain(agent),
                            "pending": [
                                (turn.reply_id, turn.item_id, turn.open)
                                for turn in agent._pending_user_turns.values()
                            ],
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                        },
                        {
                            "events": (
                                [("text", old_id, "first")]
                                if old_context
                                else []
                            ),
                            "pending": [(new_id, "", True)],
                            "context": (
                                [(old_id, "first")] if old_context else []
                            ),
                        },
                    )
                    await agent._on_model_event(
                        me.InputTranscriptionEvent(
                            item_id="u2",
                            text="second",
                        ),
                    )
                    self.assertEqual(
                        {
                            "events": self._drain(agent),
                            "pending": list(agent._pending_user_turns),
                            "current": agent._user_turn,
                            "context": [
                                (msg.id, msg.get_text_content())
                                for msg in agent.state.context
                            ],
                        },
                        {
                            "events": [
                                ("text", new_id, "second"),
                                ("end", new_id),
                            ],
                            "pending": [],
                            "current": None,
                            "context": (
                                [(old_id, "first")] if old_context else []
                            )
                            + [(new_id, "second")],
                        },
                    )

    async def test_transcription_after_transport_end_keeps_turn(self) -> None:
        """A late transcript stays in the user reply already closed."""
        model = ScriptedModel(
            [
                [
                    me.SpeechStartedEvent(item_id="u1"),
                    me.SpeechEndedEvent(item_id="u1"),
                ],
            ],
            input_audio_transcription=True,
        )
        agent = RealtimeAgent("Friday", "be brief", model)

        async def _collect() -> list[tuple[Any, ...]]:
            transport = FakeTransport(frames=1)
            async with transport:
                return [
                    (
                        event.type,
                        getattr(event, "role", None),
                        getattr(event, "delta", None),
                        getattr(event, "finished_reason", None),
                    )
                    async for event in agent.reply_stream(transport)
                    if getattr(event, "reply_id", None) == "u1"
                ]

        async with agent:
            first_events = await _collect()
            await agent._on_model_event(
                me.InputTranscriptionEvent(item_id="u1", text="hello"),
            )
            next_events = await _collect()

        self.assertEqual(
            {
                "first_events": first_events,
                "next_events": next_events,
                "context": [
                    (message.role, message.id, message.get_text_content())
                    for message in agent.state.context
                ],
            },
            {
                "first_events": [
                    ("REPLY_START", "user", None, None),
                    ("REPLY_END", None, None, "completed"),
                ],
                "next_events": [
                    ("TEXT_BLOCK_START", None, None, None),
                    ("TEXT_BLOCK_DELTA", None, "hello", None),
                    ("TEXT_BLOCK_END", None, None, None),
                ],
                "context": [("user", "u1", "hello")],
            },
        )

    async def test_user_reply_ends_after_transcription_result(self) -> None:
        """Success and failure both close their delayed user replies."""
        model = ScriptedModel(
            [
                [
                    me.SpeechStartedEvent(item_id="u1"),
                    me.SpeechEndedEvent(item_id="u1"),
                    me.ResponseCreatedEvent(item_id="r1"),
                    me.InputTranscriptionEvent(item_id="u1", text="hello"),
                    me.ResponseDoneEvent(item_id="r1"),
                    me.SpeechStartedEvent(item_id="u2"),
                    me.SpeechEndedEvent(item_id="u2"),
                    me.InputTranscriptionFailedEvent(item_id="u2"),
                ],
            ],
            input_audio_transcription=True,
        )
        agent = RealtimeAgent("Friday", "be brief", model)
        user_events = []

        async with agent:
            transport = FakeTransport(frames=3)
            async with transport:
                async for event in agent.reply_stream(transport):
                    if getattr(event, "role", None) == "user" or getattr(
                        event,
                        "reply_id",
                        None,
                    ) in {"u1", "u2"}:
                        user_events.append(
                            (
                                event.type,
                                getattr(event, "role", None),
                                getattr(event, "delta", None),
                                getattr(event, "finished_reason", None),
                            ),
                        )

        self.assertEqual(
            {
                "events": user_events,
                "context": [
                    (message.role, message.get_text_content())
                    for message in agent.state.context
                ],
            },
            {
                "events": [
                    ("REPLY_START", "user", None, None),
                    ("TEXT_BLOCK_START", None, None, None),
                    ("TEXT_BLOCK_DELTA", None, "hello", None),
                    ("TEXT_BLOCK_END", None, None, None),
                    ("REPLY_END", None, None, "completed"),
                    ("REPLY_START", "user", None, None),
                    ("REPLY_END", None, None, "completed"),
                ],
                "context": [("user", "hello")],
            },
        )
