# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Independent voice policy survives queuing and parked reply resumes."""
import asyncio
import base64
import json
from typing import Any, AsyncGenerator
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, call, patch

from fastapi import HTTPException
from chat_submission_cancellation_test import _reserve
from pydantic import ValidationError
from service_chat_locking_test import (
    _Access,
    _Storage,
    _WorkspaceManager,
    _get_toolkit,
)

from utils import MockModel

from agentscope.agent import Agent
from agentscope.app._bus_ops import (
    ChatSteeringUnavailableError,
    register_active_chat_reply,
    steer_chat_input,
    update_chat_input,
    abandon_inbox_consumer,
    cancel_chat_submission,
    delete_chat_input,
    enqueue_chat_input,
    list_chat_inputs,
    publish_session_event,
)
from agentscope.app._chat_input_store import INPUT_EXECUTION, REPLY_SUBMISSION
from agentscope.app._manager import CancelDispatcher, ChatRunRegistry
from agentscope.app._manager._chat_input_queue import ChatInputQueue
from agentscope.app._router._schema import ChatRequest, UpdateSessionRequest
from agentscope.app._router._session import update_session
from agentscope.app._router._chat import chat
from agentscope.app._service import ChatService
from agentscope.app._service._model import (
    REPLY_CHAT_CONFIG,
    REPLY_PIPELINE_VOICE,
)
from agentscope.app._service._tts_model import (
    build_reply_tts_model,
    validate_tts_model_config,
)
from agentscope.app.message_bus import InMemoryMessageBus, MessageBusKeys
from agentscope.app.middleware import SteeringMiddleware, ToolOffloadMiddleware
from agentscope.app.middleware._chat_tts_middleware import (
    ChatTTSMiddleware,
    REPLY_TTS_CONFIG,
)
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    ASRModelConfig,
    ChatModelConfig,
    ChatModelSnapshot,
    CredentialRecord,
    PipelineVoiceConfig,
    SessionConfig,
    SessionRecord,
    TTSModelConfig,
    VoiceProfileData,
    VoiceProfileRecord,
)
from agentscope.event import (
    ConfirmResult,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExternalExecutionResultEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    HintBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.state import AgentState
from agentscope.tts import TTSModelBase, TTSResponse
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.credential import OpenAICredential


def _oauth_model() -> ChatModelConfig:
    """Build a subscription configuration for model switches."""
    return ChatModelConfig(
        type="openai_oauth_credential",
        credential_id="plan",
        model="selected",
        model_class="openai_response",
        parameters={},
    )


def _tts(model: str) -> TTSModelConfig:
    """Build a distinguishable speech configuration."""
    return TTSModelConfig(
        type="openai_credential",
        credential_id="c",
        model=model,
        parameters={"voice": "alloy"},
    )


class _ReplyAgent:
    """Execute the production speech middleware without external models."""

    def __init__(
        self,
        name: str,
        state: AgentState,
        middlewares: list,
        model: object,
        model_config: object,
        **_: object,
    ) -> None:
        self.name = name
        self.state = state
        self.model = model
        self.model_config = model_config
        self.models_used = []
        self.has_steering = any(
            isinstance(mw, SteeringMiddleware) for mw in middlewares
        )
        self.has_offload = any(
            isinstance(mw, ToolOffloadMiddleware) for mw in middlewares
        )
        self.prepare_external_results = AsyncMock()
        self.speech = next(
            mw for mw in middlewares if isinstance(mw, ChatTTSMiddleware)
        )

    async def reply_stream(self, inputs: object) -> AsyncGenerator:
        """Emit reply boundaries through the actual speech policy."""
        fallback = self.model_config.fallback_model
        self.models_used.append(
            (
                self.model.config,
                fallback.config if fallback is not None else None,
            ),
        )

        async def reply(**_: object) -> AsyncGenerator:
            messages = inputs if isinstance(inputs, list) else [inputs]
            if inputs is None or isinstance(messages[0], Msg):
                self.state.reply_id = (
                    messages[0].id + "-reply"
                    if inputs is not None
                    else "inbox-reply"
                )
                yield ReplyStartEvent(
                    session_id="session-1",
                    reply_id=self.state.reply_id,
                    name=self.name,
                )
            yield ReplyEndEvent(
                session_id="session-1",
                reply_id=self.state.reply_id,
                finished_reason="completed",
            )

        async for event in self.speech.on_reply(
            self,
            {"inputs": inputs},
            reply,
        ):
            yield event


# pylint: disable-next=too-many-public-methods
class PipelineVoiceConfigTest(IsolatedAsyncioTestCase):
    """Cover ordinary chat isolation and persisted per-reply policy."""

    async def asyncSetUp(self) -> None:
        """Assemble the real chat service with in-memory dependencies."""
        self.agent = AgentRecord(
            id="agent-1",
            user_id="user-1",
            data=AgentData(name="agent"),
        )
        self.session = SessionRecord(
            id="session-1",
            user_id="user-1",
            agent_id=self.agent.id,
            config=SessionConfig(
                workspace_id="workspace-1",
                chat_model_config=ChatModelConfig(
                    type="test",
                    credential_id="c",
                    model="chat",
                    parameters={},
                ),
                pipeline_voice_config=PipelineVoiceConfig(
                    asr_model_config=ASRModelConfig(
                        type="openai_credential",
                        credential_id="c",
                        model="asr",
                        parameters={},
                    ),
                    tts_model_config=_tts("voice"),
                ),
            ),
        )
        self.storage = _Storage(self.session)
        self.bus = await self.enterAsyncContext(InMemoryMessageBus())
        self.service = ChatService(
            self.storage,
            _WorkspaceManager("."),
            object(),
            object(),
            self.bus,
            _Access(self.agent),
            custom_agent_cls=_ReplyAgent,
        )
        self.service._access.resolve_credential = AsyncMock()
        self.service.check_oauth_connection = AsyncMock()
        self.agents = []

        def create_agent(**kwargs: Any) -> _ReplyAgent:
            agent = _ReplyAgent(**kwargs)
            self.agents.append(agent)
            return agent

        self.service._agent_cls = create_agent

        async def create_model(
            _user: str,
            config: ChatModelConfig,
            _access: object,
        ) -> ChatModelBase:
            model = MagicMock(spec=ChatModelBase)
            model.config = config.model_copy(deep=True)
            return model

        self.create_model = self.enterContext(
            patch(
                "agentscope.app._service._chat.get_model",
                new=AsyncMock(side_effect=create_model),
            ),
        )
        self.enterContext(
            patch("agentscope.app._service._chat.get_toolkit", _get_toolkit),
        )
        self.validate = self.enterContext(
            patch(
                "agentscope.app._service._chat.validate_tts_model_config",
                new_callable=AsyncMock,
            ),
        )
        model = self.tts = MagicMock(spec=TTSModelBase)
        model.realtime = False
        model.__aenter__ = AsyncMock(return_value=model)
        model.__aexit__ = AsyncMock(return_value=None)
        self.create_tts = self.enterContext(
            patch(
                "agentscope.app._service._chat.build_reply_tts_model",
                new=AsyncMock(
                    side_effect=lambda _user, config, *_, **__: (
                        config,
                        model,
                    ),
                ),
            ),
        )

    async def _run(self, inputs: object, **kwargs: object) -> None:
        """Run one input through normal persistence and middleware."""
        await self.service._run_impl(
            "user-1",
            "session-1",
            "agent-1",
            inputs,
            **kwargs,
        )

    async def test_saved_event_follows_reply_write(self) -> None:
        """Notify live searches after saving, without replaying the hint."""
        writing = asyncio.Event()
        release = asyncio.Event()
        save = self.storage.upsert_message
        key = MessageBusKeys.session_events(self.session.id)
        publish = self.bus.publish
        notifications = []

        async def record(channel: str, event: dict) -> None:
            if event.get("name") == "messages_saved":
                notifications.append((channel, event["type"], event["value"]))
            await publish(channel, event)

        async def delay_reply(user: str, sid: str, msg: Msg) -> None:
            if msg.role == "assistant":
                writing.set()
                await release.wait()
            await save(user, sid, msg)

        with (
            patch.object(self.storage, "upsert_message", delay_reply),
            patch.object(self.bus, "publish", record),
        ):
            task = asyncio.create_task(self._run(UserMsg("u", "hello")))
            try:
                await asyncio.wait_for(writing.wait(), 3)
                events = [event for _, event in await self.bus.log_read(key)]
                self.assertEqual(events[-1]["type"], "REPLY_END")
                self.assertEqual(notifications, [])
            finally:
                release.set()
                await task
        self.assertEqual(notifications, [(key, "CUSTOM", {})])
        cursor = await self.bus.registry_get(
            MessageBusKeys.session_event_checkpoint(self.session.id),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
        )
        self.assertEqual(await self.bus.log_read(key, since=cursor), [])

    async def test_stop_during_reply_end(self) -> None:
        """Deliver a completed reply once even if Stop races publication."""
        for resume in (False, True):
            for stage in ("append", "publish"):
                with self.subTest(resume=resume, stage=stage):
                    await self._check_stop_during_reply_end(resume, stage)

    async def _check_stop_during_reply_end(
        self,
        resume: bool,
        stage: str,
    ) -> None:
        """Stop a new or resumed reply before log append or live delivery."""
        sid = self.session.id
        registry = ChatRunRegistry()
        self.service._run_registry = registry
        dispatcher = CancelDispatcher(self.bus, registry, object())
        reply_id = f"{stage}-reply"
        inputs: Msg | UserConfirmResultEvent
        if resume:
            self.session.state.reply_id = reply_id
            await self.storage.upsert_message(
                "user-1",
                sid,
                AssistantMsg(id=reply_id, name="agent", content=[]),
            )
            inputs = UserConfirmResultEvent(
                reply_id=reply_id,
                confirm_results=[],
            )
        else:
            inputs = UserMsg("user", "hello", id=stage)

        append = self.bus.log_append
        publish = self.bus.publish
        logged = []
        live = []

        async def log(key: str, event: dict, **kwargs: Any) -> str:
            if event.get("type") == "REPLY_END" and stage == "append":
                dispatcher._interrupt_session(sid)
                await asyncio.sleep(0)
            cursor = await append(key, event, **kwargs)
            if event.get("type") == "REPLY_END":
                logged.append((cursor, event))
            return cursor

        async def send(key: str, event: dict) -> None:
            if event.get("type") == "REPLY_END" and stage == "publish":
                dispatcher._interrupt_session(sid)
                await asyncio.sleep(0)
            await publish(key, event)
            if event.get("type") == "REPLY_END":
                live.append((event["_entry_id"], event["id"]))

        with (
            patch.object(self.bus, "log_append", log),
            patch.object(self.bus, "publish", send),
            patch(
                "agentscope.app._service._chat.has_pending_inbox_or_release",
                side_effect=[True, False],
            ),
        ):
            task = registry.spawn(self._run(inputs), session_id=sid)
            with self.assertRaises(asyncio.CancelledError):
                await task

        reply = await self.storage.get_message("user-1", sid, reply_id)
        cursor = await self.bus.registry_get(
            MessageBusKeys.session_event_checkpoint(sid),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
        )
        self.assertEqual(
            [
                (c, e["reply_id"], e["finished_reason"], e["created_at"])
                for c, e in logged
            ],
            [(cursor, reply_id, "completed", reply.finished_at)],
        )
        self.assertEqual(live, [(cursor, logged[0][1]["id"])])
        self.assertEqual(reply.finished_reason, "completed")

    async def test_interrupt_during_tts(self) -> None:
        """End the visible reply when cancelled while draining speech."""
        await self._check_interrupt_during_tts(repeated=False)

    async def test_repeated_interrupt_during_tts(self) -> None:
        """Keep the terminal event and checkpoint through repeated stops."""
        await self._check_interrupt_during_tts(repeated=True)

    async def _check_interrupt_during_tts(self, repeated: bool) -> None:
        """Interrupt speech after the first audio chunk reaches the bus."""
        streaming = asyncio.Event()
        ends = []
        lock = MessageBusKeys.session_lock(self.session.id)

        async def stop_again() -> None:
            task.cancel()
            await asyncio.sleep(0)
            self.assertTrue(await self.bus.is_locked(lock))

        async def publish(
            bus: InMemoryMessageBus,
            sid: str,
            event: dict,
            **kwargs: Any,
        ) -> str:
            if repeated and event["type"] == "REPLY_END":
                await stop_again()
            cursor = await publish_session_event(bus, sid, event, **kwargs)
            if event["type"] == "REPLY_END":
                ends.append((cursor, event))
            return cursor

        async def abandon(
            bus: InMemoryMessageBus,
            *,
            user_id: str,
            session_id: str,
            agent_id: str,
            **kwargs: Any,
        ) -> None:
            if repeated:
                await stop_again()
            await abandon_inbox_consumer(
                bus,
                user_id=user_id,
                session_id=session_id,
                agent_id=agent_id,
                **kwargs,
            )

        async def speech() -> AsyncGenerator:
            yield TTSResponse(
                content=DataBlock(
                    source=Base64Source(data="YWJj", media_type="audio/wav"),
                ),
            )
            streaming.set()
            await asyncio.Event().wait()

        self.service._agent_cls = Agent
        self.session.config.tts_model_config = _tts("ordinary")
        model = MockModel()
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="Hi")], is_last=True)],
        )
        self.create_model.side_effect = None
        self.create_model.return_value = model
        self.tts.synthesize = AsyncMock(return_value=speech())
        with (
            patch(
                "agentscope.app._service._chat.get_toolkit",
                new=AsyncMock(return_value=None),
            ),
            patch(
                "agentscope.app._service._chat.publish_session_event",
                publish,
            ),
            patch(
                "agentscope.app._service._chat.abandon_inbox_consumer",
                abandon,
            ),
        ):
            task = asyncio.create_task(self._run(UserMsg("user", "hello")))
            try:
                await asyncio.wait_for(streaming.wait(), 3)
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        self.assertFalse(await self.bus.is_locked(lock))
        key = MessageBusKeys.session_events(self.session.id)
        cursor = await self.bus.registry_get(
            MessageBusKeys.session_event_checkpoint(self.session.id),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
        )
        reply = self.storage.messages[-1]
        self.assertEqual(
            [(c, e["reply_id"], e["finished_reason"]) for c, e in ends],
            [(cursor, reply.id, "interrupted")],
        )
        self.assertEqual(await self.bus.log_read(key), ends)
        self.assertEqual(
            (
                reply.finished_at,
                reply.finished_reason,
                reply.get_text_content(),
                reply.get_content_blocks("data")[0].source.data,
            ),
            (ends[0][1]["created_at"], "interrupted", "Hi", "YWJj"),
        )

    async def test_persist_partial_and_completed_audio(self) -> None:
        """Checkpoint interleaved blocks even without the final block end."""

        async def reply_stream(
            agent: _ReplyAgent,
            inputs: Msg,
        ) -> AsyncGenerator:
            reply_id = agent.state.reply_id = f"{inputs.id}-audio"
            yield ReplyStartEvent(
                session_id="session-1",
                reply_id=reply_id,
                name="agent",
            )
            for block in ("closed", "partial"):
                yield DataBlockStartEvent(
                    reply_id=reply_id,
                    block_id=block,
                    media_type="audio/mpeg",
                )
            for chunk in (b"a", b"bc", b"def"):
                for block in ("closed", "partial"):
                    yield DataBlockDeltaEvent(
                        reply_id=reply_id,
                        block_id=block,
                        media_type="audio/mpeg",
                        data=base64.b64encode(chunk).decode("ascii"),
                    )
            yield DataBlockEndEvent(reply_id=reply_id, block_id="closed")
            yield ReplyEndEvent(
                session_id="session-1",
                reply_id=reply_id,
                finished_reason="interrupted",
            )

        with patch.object(_ReplyAgent, "reply_stream", reply_stream):
            await self._run(UserMsg("user", "speak", id="input"))
        reply = await self.storage.get_message(
            "user-1",
            "session-1",
            "input-audio",
        )
        self.assertEqual(reply.finished_reason, "interrupted")
        self.assertEqual(
            [
                (b.id, b.source.data, bool(b.finished_at))
                for b in reply.get_content_blocks("data")
            ],
            [("closed", "YWJjZGVm", True), ("partial", "YWJjZGVm", False)],
        )

    async def test_submission_binding_survives_message_reuse(self) -> None:
        """The real queue/service binds each submission before reply events."""
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        replies = ["A", "B"]
        queue_ids = {}

        async def reply_stream(
            agent: _ReplyAgent,
            inputs: object,
        ) -> AsyncGenerator:
            self.assertIsInstance(inputs, Msg)
            agent.state.reply_id = replies.pop(0)
            yield ReplyStartEvent(
                session_id="session-1",
                reply_id=agent.state.reply_id,
                name=agent.name,
            )
            # The service has persisted the binding before advancing here.
            self.assertEqual(
                await self.service.input_result(
                    "user-1",
                    "session-1",
                    "agent-1",
                    "shared",
                    submission_id=agent.state.reply_id,
                ),
                {
                    "state": "reply",
                    "reply_id": agent.state.reply_id,
                    "queue_item_id": queue_ids[agent.state.reply_id],
                },
            )
            yield ReplyEndEvent(
                session_id="session-1",
                reply_id=agent.state.reply_id,
                finished_reason="completed",
            )

        with patch.object(_ReplyAgent, "reply_stream", reply_stream):
            for submission in ("A", "B"):
                await _reserve(
                    self.bus,
                    submission,
                    "user-1",
                    "session-1",
                    "agent-1",
                )
                item = await enqueue_chat_input(
                    self.bus,
                    "user-1",
                    "session-1",
                    "agent-1",
                    UserMsg("user", "voice", id="shared"),
                    submission_id=submission,
                )
                queue_ids[submission] = item["id"]
                self.assertTrue(
                    await queue.drain_chat_inputs(
                        "user-1",
                        "session-1",
                        "agent-1",
                    ),
                )
        for submission in ("A", "B"):
            saved = await self.storage.get_message(
                "user-1",
                "session-1",
                submission,
            )
            self.assertEqual(
                saved.metadata[REPLY_SUBMISSION],
                {"submission_id": submission, "message_ids": ["shared"]},
            )
            raw = await self.bus.registry_get(
                MessageBusKeys.chat_submissions("session-1"),
                submission,
            )
            self.assertIn("retire_at", json.loads(raw))
            self.assertEqual(
                await self.service.input_result(
                    "user-1",
                    "session-1",
                    "agent-1",
                    "shared",
                    submission_id=submission,
                ),
                {
                    "state": "finished",
                    "reply_id": submission,
                    "queue_item_id": queue_ids[submission],
                },
            )

    async def test_cancel_during_service_initialization(self) -> None:
        """Real service assembly propagates cancellation before reply start."""
        # pylint: disable=cell-var-from-loop
        registry = ChatRunRegistry()
        self.service._run_registry = registry
        queue = ChatInputQueue(
            self.bus,
            self.storage,
            self.service,
            registry,
        )
        self.addAsyncCleanup(queue.close)
        dispatcher = CancelDispatcher(self.bus, registry, MagicMock())
        async with registry, dispatcher:
            for factory in (
                "get_model",
                "get_toolkit",
                "build_reply_tts_model",
            ):
                with self.subTest(factory=factory):
                    await _reserve(
                        self.bus,
                        factory,
                        "user-1",
                        "session-1",
                        "agent-1",
                    )
                    entered = asyncio.Event()

                    async def block(*_args: object, **_kw: object) -> None:
                        entered.set()
                        await asyncio.Event().wait()

                    item = await enqueue_chat_input(
                        self.bus,
                        "user-1",
                        "session-1",
                        "agent-1",
                        UserMsg("user", "voice", id=factory),
                        submission_id=factory,
                        pipeline_tts_config=_tts("voice"),
                    )
                    with patch(
                        f"agentscope.app._service._chat.{factory}",
                        new=AsyncMock(side_effect=block),
                    ):
                        task = registry.spawn(
                            queue.drain_chat_inputs(
                                "user-1",
                                "session-1",
                                "agent-1",
                            ),
                            session_id="session-1",
                        )
                        await asyncio.wait_for(entered.wait(), 2)
                        self.assertEqual(
                            await cancel_chat_submission(
                                self.bus,
                                "user-1",
                                "session-1",
                                "agent-1",
                                factory,
                            ),
                            {
                                "state": "started",
                                "queue_item_id": item["id"],
                            },
                        )
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, 2)
                    self.assertEqual(
                        await cancel_chat_submission(
                            self.bus,
                            "user-1",
                            "session-1",
                            "agent-1",
                            factory,
                        ),
                        {
                            "state": "cancelled",
                            "queue_item_id": item["id"],
                        },
                    )

    async def _park_voice_reply(self) -> Msg:
        """Persist a reply awaiting confirmation with a stale credential."""
        current = self.session.config.chat_model_config
        old = current.model_copy(update={"credential_id": "deleted"})
        reply = AssistantMsg(
            id="parked",
            name=self.agent.data.name,
            content=[
                ToolCallBlock(
                    id="tool",
                    name="ask",
                    input="{}",
                    state="asking",
                ),
            ],
            metadata={
                REPLY_CHAT_CONFIG: ChatModelSnapshot(
                    primary=old,
                    fallback=old,
                ).model_dump(mode="json"),
            },
        )
        self.session.state.reply_id = reply.id
        self.session.state.context.append(reply.model_copy(deep=True))
        await self.storage.upsert_message("user-1", "session-1", reply)
        return reply

    async def test_stop_parked_reply_after_credential_removed(self) -> None:
        """Stopping closes the original tools and unblocks queued chat."""
        current = self.session.config.chat_model_config
        reply = await self._park_voice_reply()
        reply.metadata[REPLY_SUBMISSION] = {
            "submission_id": "voice-id",
            "message_ids": ["shared"],
        }
        await self.storage.upsert_message("user-1", "session-1", reply)
        # A fresh bus has no leases, but the original parked reply survives.
        self.bus = await self.enterAsyncContext(InMemoryMessageBus())
        self.service._message_bus = self.bus
        for sub, mid, expected in (
            ("voice-id", "shared", {"state": "reply", "reply_id": reply.id}),
            ("other", "shared", {"state": "finished", "reply_id": None}),
            ("voice-id", "other", {"state": "unknown", "reply_id": None}),
        ):
            self.assertEqual(
                await self.service.input_result(
                    "user-1",
                    "session-1",
                    "agent-1",
                    mid,
                    sub,
                ),
                expected,
            )
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        await enqueue_chat_input(
            self.bus,
            "user-1",
            "session-1",
            "agent-1",
            UserMsg("user", "next", id="next"),
        )
        published = self.enterContext(
            patch.object(self.bus, "log_append", wraps=self.bus.log_append),
        )
        with patch(
            "agentscope.app._service._chat.get_model",
            side_effect=LookupError("Credential deleted"),
        ) as load:
            await self._run(UserInterruptEvent(reply_id=reply.id))
            await self._run(UserInterruptEvent(reply_id=reply.id))
            load.assert_not_awaited()
        events = [entry.args[1] for entry in published.await_args_list]
        self.assertEqual(
            [(event["type"], event["reply_id"]) for event in events],
            [
                ("REPLY_START", "parked"),
                ("TOOL_RESULT_START", "parked"),
                ("TOOL_RESULT_TEXT_DELTA", "parked"),
                ("TOOL_RESULT_END", "parked"),
                ("REPLY_END", "parked"),
            ],
        )
        self.assertEqual(events[-1]["finished_reason"], "interrupted")
        closed = await self.storage.get_message(
            "user-1",
            "session-1",
            reply.id,
        )
        self.assertEqual(closed.finished_reason, "interrupted")
        self.assertEqual(closed.metadata, reply.metadata)
        self.assertEqual(
            await self.service.input_result(
                "user-1",
                "session-1",
                "agent-1",
                "shared",
                "voice-id",
            ),
            {"state": "finished", "reply_id": reply.id},
        )
        for message in (closed, self.session.state.context[-1]):
            self.assertEqual(
                [(b.type, b.id, b.state) for b in message.content],
                [
                    ("tool_call", "tool", "finished"),
                    ("tool_result", "tool", "interrupted"),
                ],
            )
        self.assertTrue(
            await queue.drain_chat_inputs("user-1", "session-1", "agent-1"),
        )
        self.assertEqual(
            [agent.models_used for agent in self.agents],
            [[(current, None)]],
        )

    async def test_parked_stop_survives_failed_live_delivery(self) -> None:
        """Missing live events remain replayable after state is committed."""
        reply = await self._park_voice_reply()
        key = MessageBusKeys.session_events(self.session.id)
        publish = self.bus.publish

        async def fail_live(channel: str, payload: dict) -> None:
            if channel == key:
                raise ConnectionError("Live subscriber disconnected")
            await publish(channel, payload)

        with patch.object(self.bus, "publish", side_effect=fail_live):
            await self._run(UserInterruptEvent(reply_id=reply.id))

        replay = await self.bus.log_read(key)
        cursor = await self.bus.registry_get(
            MessageBusKeys.session_event_checkpoint(self.session.id),
            MessageBusKeys.SESSION_EVENT_CURSOR_FIELD,
        )
        self.assertEqual(cursor, replay[-1][0])
        self.assertEqual(
            [(e["reply_id"], e["type"]) for _, e in replay],
            [
                (reply.id, "REPLY_START"),
                (reply.id, "TOOL_RESULT_START"),
                (reply.id, "TOOL_RESULT_TEXT_DELTA"),
                (reply.id, "TOOL_RESULT_END"),
                (reply.id, "REPLY_END"),
            ],
        )
        persisted = await self.storage.get_message(
            "user-1",
            self.session.id,
            reply.id,
        )
        self.assertEqual(persisted.finished_reason, "interrupted")
        self.assertEqual(
            self.session.state.get_awaiting_tool_calls(self.agent.data.name),
            [],
        )
        self.assertEqual({m.id for m in self.storage.messages}, {reply.id})

    async def test_snapshot_queue_resume_and_next_ordinary_reply(self) -> None:
        """Queued voice keeps its policy; subsequent chat stays silent."""
        voice_model = self.session.config.chat_model_config.model_copy(
            update={"model": "voice-llm", "parameters": {"temperature": 0.2}},
        )
        self.session.config.pipeline_voice_config.chat_model_config = (
            voice_model
        )
        models, snapshot = await self.service.pipeline_snapshot(self.session)
        original = snapshot.model_dump(mode="json")
        with patch.object(
            self.storage,
            "get_session",
            wraps=self.storage.get_session,
        ) as get_session:
            response = await chat(
                ChatRequest(
                    agent_id="agent-1",
                    session_id="session-1",
                    input=UserMsg("user", "voice input", id="voice"),
                    mode="pipeline_voice",
                ),
                user_id="user-1",
                storage=self.storage,
                chat_service=self.service,
                chat_run_registry=None,
                message_bus=self.bus,
            )
        get_session.assert_awaited_once_with("user-1", "agent-1", "session-1")
        self.assertEqual(response.status, "queued")
        snapshot.parameters["voice"] = "changed locally"
        self.session.config.pipeline_voice_config.tts_model_config = _tts(
            "changed session",
        )
        self.session.config.pipeline_voice_config.chat_model_config = (
            voice_model.model_copy(update={"model": "new-voice"})
        )
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        self.assertTrue(
            await queue.drain_chat_inputs("user-1", "session-1", "agent-1"),
        )
        reply = await self.storage.get_message(
            "user-1",
            "session-1",
            "voice-reply",
        )
        self.assertEqual(
            reply.metadata,
            {
                REPLY_PIPELINE_VOICE: True,
                REPLY_TTS_CONFIG: original,
                REPLY_CHAT_CONFIG: models.model_dump(mode="json"),
            },
        )
        with patch.object(
            self.storage,
            "get_message",
            wraps=self.storage.get_message,
        ) as get_message:
            await self._run(
                UserConfirmResultEvent(
                    reply_id="voice-reply",
                    confirm_results=[],
                ),
            )
        get_message.assert_awaited_once_with("user-1", "session-1", reply.id)
        await self._run(UserMsg("user", "ordinary", id="ordinary"))
        self.assertEqual(
            [
                c.args[1].model_dump(mode="json")
                for c in self.create_tts.await_args_list
            ],
            [original, original],
        )
        ordinary = await self.storage.get_message(
            "user-1",
            "session-1",
            "ordinary-reply",
        )
        self.assertEqual(ordinary.metadata, {})
        self.assertEqual(
            [agent.models_used for agent in self.agents],
            [
                [(voice_model, None)],
                [(voice_model, None)],
                [(self.session.config.chat_model_config, None)],
            ],
        )
        self.assertIsNone(self.session.config.tts_model_config)

    async def _enqueue_text_turn(self, message: UserMsg) -> str:
        """Admit a message before the worker reads the latest settings."""
        result = await chat(
            ChatRequest(
                agent_id=self.agent.id,
                session_id=self.session.id,
                input=message,
            ),
            user_id=self.session.user_id,
            storage=self.storage,
            chat_service=self.service,
            chat_run_registry=None,
            message_bus=self.bus,
        )
        return result.queue_item_id

    async def _resume_approval(self, reply_id: str) -> None:
        """Put the saved reply on an approval card and answer it."""
        reply = await self.storage.get_message("user-1", "session-1", reply_id)
        tool = ToolCallBlock(id="t", name="ask", input="{}", state="asking")
        reply.content = [tool]
        reply.finished_reason = None
        reply.set_confirmation_request(tool.id, "card")
        self.session.state.context = [reply.model_copy(deep=True)]
        await self.storage.upsert_message("user-1", "session-1", reply)
        await self._run(
            UserConfirmResultEvent(
                reply_id=reply.id,
                confirm_results=[
                    ConfirmResult(
                        confirmed=True,
                        request_id="card",
                        tool_call=tool,
                    ),
                ],
            ),
        )

    async def test_queued_model_switch(self) -> None:
        """Use live API-key settings until a switch crosses into OAuth."""
        scope = ("user-1", "session-1", "agent-1")
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        config = self.session.config
        first = config.chat_model_config
        second = first.model_copy(update={"model": "second"})
        backup = first.model_copy(update={"model": "backup"})
        await self._enqueue_text_turn(UserMsg("user", "a", id="a"))
        config.chat_model_config = second
        config.fallback_chat_model_config = backup
        self.assertTrue(await queue.drain_chat_inputs(*scope))
        self.assertEqual(self.agents[-1].models_used, [(second, backup)])

        await self._enqueue_text_turn(UserMsg("user", "b", id="b"))
        config.chat_model_config = _oauth_model()
        config.fallback_chat_model_config = None
        with patch("agentscope.app._service._chat.get_oauth_model") as plan:
            self.assertTrue(await queue.drain_chat_inputs(*scope))
            plan.assert_not_called()
        self.assertEqual(
            [agent.models_used for agent in self.agents],
            [[(second, backup)], [(second, backup)]],
        )
        reply = await self.storage.get_message(*scope[:2], "b-reply")
        self.assertEqual(reply.finished_reason, "completed")
        self.assertTrue(self.agents[-1].has_offload)
        self.assertNotIn("steerable", reply.metadata)
        self.assertEqual(await list_chat_inputs(self.bus, "session-1"), [])

    async def test_parked_ordinary_reply_after_oauth_switch(self) -> None:
        """Resume a parked API-key tool call with its prior model pair."""
        config = self.session.config
        primary = config.chat_model_config
        backup = primary.model_copy(update={"model": "backup"})
        config.fallback_chat_model_config = backup

        async def park(agent: _ReplyAgent, inputs: Msg) -> AsyncGenerator:
            agent.state.reply_id = inputs.id
            yield ReplyStartEvent(
                session_id="session-1",
                reply_id=inputs.id,
                name="agent",
            )

        with patch.object(_ReplyAgent, "reply_stream", park):
            await self._run(UserMsg("user", "pause", id="parked"))
        config.chat_model_config = _oauth_model()
        config.fallback_chat_model_config = None
        await self._resume_approval("parked")
        self.assertEqual(self.agents[-1].models_used, [(primary, backup)])

    async def test_legacy_queue_cannot_borrow_oauth(self) -> None:
        """A legacy item with no snapshot cannot spend a subscription."""
        scope = ("user-1", "session-1", "agent-1")
        await enqueue_chat_input(self.bus, *scope, UserMsg("user", "old"))
        self.session.config.chat_model_config = _oauth_model()
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        with patch("agentscope.app._service._chat.get_oauth_model") as plan:
            self.assertTrue(await queue.drain_chat_inputs(*scope))
            plan.assert_not_called()
        self.create_model.assert_not_awaited()
        self.assertEqual(
            [
                msg.finished_reason
                for msg in self.storage.messages
                if msg.role == "assistant"
            ],
            ["error"],
        )

    async def test_media_arriving_before_oauth_dispatch(self) -> None:
        """Catch incompatible context added after the message was queued."""
        plan = _oauth_model()
        self.session.config.chat_model_config = plan
        audio = Base64Source(data="YWJj", media_type="audio/wav")
        self.session.state.context = [
            UserMsg("user", [DataBlock(source=audio)]),
        ]
        with patch("agentscope.app._service._chat.get_oauth_model") as model:
            await self._run(
                UserMsg("user", "continue"),
                queued_chat_config=ChatModelSnapshot(primary=plan),
            )
            model.assert_not_awaited()
        self.assertEqual(
            self.storage.messages[-1].error.type,
            "unsupported_media",
        )

    async def test_background_result_after_oauth_switch(self) -> None:
        """Defer a late tool result until the next interactive turn."""
        await self._run(UserMsg("user", "start"))
        self.assertTrue(self.agents[-1].has_offload)
        history = list(self.storage.messages)
        self.create_model.reset_mock()
        plan = _oauth_model()
        self.session.config.chat_model_config = plan
        inbox = MessageBusKeys.inbox(self.session.id)
        result = HintBlock(source="tool_output", hint="finished")
        payload = result.model_dump(mode="json")
        entry = await self.bus.queue_push(inbox, payload)
        model = MockModel(
            mock_chat_responses=[
                ChatResponse(content=[TextBlock(text="ok")], is_last=True),
            ],
        )
        with patch(
            "agentscope.app._service._chat.get_oauth_model",
            return_value=model,
        ) as oauth:
            await self._run(None, wakeup=True)
            self.assertEqual(self.storage.messages, history)
            self.assertEqual(
                await self.bus.queue_read(inbox),
                [(entry, payload)],
            )
            self.create_model.assert_not_awaited()
            oauth.assert_not_awaited()

            self.service._agent_cls = Agent
            self.service._access.oauth = SimpleNamespace(
                config=SimpleNamespace(mode="manual_callback"),
            )
            await self._run(
                UserMsg("user", "continue"),
                queued_chat_config=ChatModelSnapshot(primary=plan),
            )
        self.assertEqual(model.cnt, 1)
        self.assertEqual(await self.bus.queue_read(inbox), [])
        reply = self.storage.messages[-1]
        self.assertEqual(reply.finished_reason, "completed")
        self.assertEqual(
            [
                block.hint
                for block in reply.content
                if block.type == "hint" and block.source == result.source
            ],
            [result.hint],
        )

    async def test_oauth_queue_edit_uses_original_model(self) -> None:
        """Reject an invalid edit before replacing the original input."""
        scope = ("user-1", "session-1", "agent-1")
        config = self.session.config
        ordinary = config.chat_model_config
        config.chat_model_config = _oauth_model()
        item = await self._enqueue_text_turn(UserMsg("user", "original"))
        config.chat_model_config = ordinary
        before = await list_chat_inputs(self.bus, scope[1])
        picture = DataBlock(
            source=Base64Source(data="YWJj", media_type="image/png"),
        )
        text = UserMsg("user", "edited")
        with self.assertRaises(HTTPException) as error:
            await update_chat_input(
                self.bus,
                *scope,
                item,
                [text, UserMsg("user", [picture])],
            )
        self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(error.exception.detail["code"], "oauth_text_only")
        self.assertEqual(await list_chat_inputs(self.bus, scope[1]), before)
        self.assertEqual(
            await update_chat_input(self.bus, *scope, item, text),
            [{**before[0], "input": text.model_dump(mode="json")}],
        )

    async def test_oauth_steering_both_directions(self) -> None:
        """Never inject a plan message or steer a new or resumed plan reply."""
        scope = ("user-1", "session-1", "agent-1")
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        ordinary = self.session.config.chat_model_config
        plan = _oauth_model()
        self.session.config.chat_model_config = plan
        self.service._access.oauth = SimpleNamespace(
            config=SimpleNamespace(mode="local_browser"),
        )
        first = await self._enqueue_text_turn(UserMsg("user", "a", id="a"))
        lock = MessageBusKeys.session_lock(scope[1])
        async with self.bus.acquire_lock(lock):
            await register_active_chat_reply(self.bus, scope[1], "old")
            with self.assertRaises(ChatSteeringUnavailableError):
                await steer_chat_input(self.bus, *scope, first, "old")

        self.session.config.chat_model_config = ordinary
        picture = DataBlock(
            source=Base64Source(data="YWJj", media_type="image/png"),
        )
        second = await self._enqueue_text_turn(UserMsg("user", [picture]))
        before = await list_chat_inputs(self.bus, scope[1])
        attempts = []
        starts = []

        async def observe(bus: Any, sid: str, event: dict, **kw: Any) -> str:
            if event["type"] == "REPLY_START":
                starts.append(event["metadata"].get("steerable"))
                try:
                    await steer_chat_input(
                        bus,
                        *scope,
                        second,
                        event["reply_id"],
                    )
                except ChatSteeringUnavailableError:
                    attempts.append("blocked")
                else:
                    attempts.append("accepted")
            return await publish_session_event(bus, sid, event, **kw)

        with (
            patch(
                "agentscope.app._service._chat.get_oauth_model",
                return_value=SimpleNamespace(config=plan),
            ),
            patch(
                "agentscope.app._service._chat.publish_session_event",
                observe,
            ),
        ):
            self.assertTrue(await queue.drain_chat_inputs(*scope))
            await self._resume_approval("a-reply")
        self.assertEqual(attempts, ["blocked", "blocked"])
        self.assertEqual(
            [
                (a.models_used, a.has_steering, a.has_offload)
                for a in self.agents
            ],
            [([(plan, None)], False, False)] * 2,
        )
        self.assertEqual([item["steerable"] for item in before], [False, True])
        self.assertEqual(starts, [False, False])
        reply = await self.storage.get_message(*scope[:2], "a-reply")
        self.assertFalse(reply.metadata["steerable"])
        remaining = await list_chat_inputs(self.bus, scope[1])
        self.assertEqual(remaining, before[1:])
        self.assertEqual(
            await self.bus.registry_getall(
                MessageBusKeys.chat_active_reply_registry(),
            ),
            {},
        )

    async def test_ordinary_resume_uses_live_models_and_tts(self) -> None:
        """Ordinary replies use live settings on each tool continuation."""
        primary = self.session.config.chat_model_config
        await self._run(UserMsg("user", "ordinary", id="ordinary"))
        reply_id = "ordinary-reply"
        reply = await self.storage.get_message("user-1", "session-1", reply_id)
        # Earlier builds also attached voice snapshots to ordinary replies.
        reply.metadata.update(
            {
                REPLY_CHAT_CONFIG: ChatModelSnapshot(
                    primary=primary,
                ).model_dump(mode="json"),
                REPLY_TTS_CONFIG: None,
            },
        )
        await self.storage.upsert_message("user-1", "session-1", reply)
        updated = primary.model_copy(update={"model": "replacement"})
        fallback = primary.model_copy(update={"model": "backup"})
        self.session.config.chat_model_config = updated
        self.session.config.fallback_chat_model_config = fallback
        self.session.config.tts_model_config = _tts("ordinary")
        await self._run(
            UserConfirmResultEvent(reply_id=reply_id, confirm_results=[]),
        )
        self.session.config.tts_model_config = None
        # Park the reply on a submitted call before returning its result.
        tool = ToolCallBlock(
            id="tool",
            name="lookup",
            input="{}",
            state="submitted",
        )
        reply.content = [tool]
        reply.finished_reason = None
        self.session.state.context = [reply.model_copy(deep=True)]
        await self.storage.upsert_message("user-1", "session-1", reply)
        result = ExternalExecutionResultEvent(
            reply_id=reply_id,
            execution_results=[
                ToolResultBlock(
                    id=tool.id,
                    name=tool.name,
                    output="done",
                    state="success",
                ),
            ],
        )
        await self._run(result)
        self.agents[-1].prepare_external_results.assert_awaited_once_with(
            result,
        )
        await self._run(UserMsg("user", "next", id="next"))
        self.assertEqual(
            [agent.models_used for agent in self.agents],
            [[(primary, None)]] + [[(updated, fallback)]] * 3,
        )
        self.assertEqual(
            [c.args[1] for c in self.create_tts.await_args_list],
            [_tts("ordinary")],
        )

    async def test_follow_chat_freezes_primary_and_fallback(self) -> None:
        """Following captures the effective pair, not a mutable reference."""
        primary = self.session.config.chat_model_config.model_copy(deep=True)
        fallback = primary.model_copy(update={"model": "backup"})
        self.session.config.fallback_chat_model_config = fallback
        models, speech = await self.service.pipeline_snapshot(self.session)
        self.service._access.resolve_credential.assert_awaited_once_with(
            "user-1",
            primary.credential_id,
        )
        self.session.config.chat_model_config = primary.model_copy(
            update={"model": "changed"},
        )
        self.session.config.fallback_chat_model_config = None
        await self._run(
            UserMsg("user", "follow", id="follow"),
            pipeline_chat_config=models,
            pipeline_tts_config=speech,
        )
        # Older Web UI voice replies have a submission binding only.
        reply = await self.storage.get_message(
            "user-1",
            "session-1",
            "follow-reply",
        )
        del reply.metadata[REPLY_PIPELINE_VOICE]
        reply.metadata[REPLY_SUBMISSION] = {
            "submission_id": "voice-id",
            "message_ids": ["follow"],
        }
        await self.storage.upsert_message("user-1", "session-1", reply)
        await self._run(
            UserConfirmResultEvent(
                reply_id="follow-reply",
                confirm_results=[],
            ),
        )
        self.assertEqual(
            [agent.models_used for agent in self.agents],
            [[(primary, fallback)], [(primary, fallback)]],
        )

    async def test_inbox_followups_skip_bound_input_writes(self) -> None:
        """A binding written at reply start survives later checkpoints."""
        inputs = [UserMsg("u", mid, id=mid) for mid in ("first", "second")]
        with patch(
            "agentscope.app._service._chat.has_pending_inbox_or_release",
            side_effect=[True, True, False],
        ):
            await self._run(inputs)
        receipt = {"reply_id": "first-reply", "finished": False}
        self.assertEqual(
            [
                (msg.id, msg.metadata.get(INPUT_EXECUTION))
                for msg in self.storage.messages
                if msg.role == "user"
            ],
            [
                (mid, binding)
                for binding in (None, receipt)
                for mid in ("first", "second")
            ],
        )

    async def test_checkpoint_retries_only_unwritten_bindings(self) -> None:
        """A partial batch failure leaves the remaining inputs to persist."""
        inputs = [UserMsg("u", mid, id=mid) for mid in ("one", "two", "end")]
        write = self.storage.upsert_message
        attempts = []

        async def fail_second(user: str, session: str, msg: Msg) -> None:
            if msg.metadata.get(INPUT_EXECUTION):
                attempts.append(msg.id)
                if attempts == ["one", "two"]:
                    raise ConnectionError("binding write failed")
            await write(user, session, msg)

        with patch.object(self.storage, "upsert_message", fail_second):
            await self._run(inputs)
        self.assertEqual(attempts, ["one", "two", "two", "end"])
        self.assertEqual(
            [
                (msg.id, msg.metadata[INPUT_EXECUTION])
                for msg in self.storage.messages
                if INPUT_EXECUTION in msg.metadata
            ],
            [
                (msg.id, {"reply_id": "one-reply", "finished": False})
                for msg in inputs
            ],
        )

    async def test_same_run_restores_ordinary_models(self) -> None:
        """An inbox followup uses ordinary LLM/fallback after a voice reply."""
        primary = self.session.config.chat_model_config
        fallback = primary.model_copy(update={"model": "backup"})
        self.session.config.fallback_chat_model_config = fallback
        voice = primary.model_copy(update={"model": "voice"})
        self.session.config.pipeline_voice_config.chat_model_config = voice
        models, speech = await self.service.pipeline_snapshot(self.session)
        self.assertEqual(models, ChatModelSnapshot(primary=voice))
        with patch(
            "agentscope.app._service._chat.has_pending_inbox_or_release",
            side_effect=[True, False],
        ):
            await self._run(
                UserMsg("user", "voice", id="voice"),
                pipeline_chat_config=models,
                pipeline_tts_config=speech,
            )
        self.assertEqual(
            self.agents[0].models_used,
            [(voice, None), (primary, fallback)],
        )
        reply = await self.storage.get_message(
            "user-1",
            "session-1",
            "inbox-reply",
        )
        self.assertEqual(reply.metadata, {})

    async def test_independent_llm_without_normal_model(self) -> None:
        """A voice model is sufficient even when ordinary chat is unset."""
        voice = self.session.config.chat_model_config
        self.session.config.chat_model_config = None
        self.session.config.pipeline_voice_config.chat_model_config = voice
        models, speech = await self.service.pipeline_snapshot(self.session)
        with patch(
            "agentscope.app._service._chat.has_pending_inbox_or_release",
            side_effect=[True, False],
        ):
            await self._run(
                UserMsg("user", "voice"),
                pipeline_chat_config=models,
                pipeline_tts_config=speech,
            )
        self.assertEqual(self.agents[0].models_used, [(voice, None)] * 2)
        followup = await self.storage.get_message(
            "user-1",
            "session-1",
            "inbox-reply",
        )
        self.session.config.pipeline_voice_config.chat_model_config = None
        with self.assertRaises(HTTPException) as error:
            await self.service.pipeline_snapshot(self.session)
        self.assertEqual(error.exception.status_code, 422)

        tool = ToolCallBlock(id="tool", name="ask", input="{}", state="asking")
        followup.content = [tool]
        followup.finished_reason = None
        confirm = UserConfirmResultEvent(
            reply_id=followup.id,
            confirm_results=[ConfirmResult(confirmed=True, tool_call=tool)],
        )
        ordinary = voice.model_copy(update={"model": "ordinary"})
        for current in (None, ordinary):
            with self.subTest(current=current):
                await self.storage.upsert_message(
                    "user-1",
                    "session-1",
                    followup,
                )
                self.session.state.context = [followup.model_copy(deep=True)]
                self.session.config.chat_model_config = current
                self.session.config.tts_model_config = _tts("ordinary")
                self.create_tts.reset_mock()
                await self._run(confirm)
                self.assertEqual(
                    self.agents[-1].models_used,
                    [(current or voice, None)],
                )
                self.assertEqual(
                    [
                        (c.args[1], c.kwargs["use_snapshot"])
                        for c in self.create_tts.await_args_list
                    ],
                    [(_tts("ordinary"), False)],
                )
        self.assertEqual(
            followup.metadata,
            {REPLY_CHAT_CONFIG: models.model_dump(mode="json")},
        )

    async def test_inaccessible_voice_model_is_rejected(self) -> None:
        """Snapshotting does not bypass credential access checks."""
        self.service._access.resolve_credential.side_effect = HTTPException(
            status_code=404,
        )
        with self.assertRaises(HTTPException) as error:
            await self.service.pipeline_snapshot(self.session)
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(await list_chat_inputs(self.bus, "session-1"), [])

    async def test_distinct_fallback_credential_is_checked(self) -> None:
        """Reject a fallback whose credential is unavailable to the user."""
        primary = self.session.config.chat_model_config
        self.session.config.fallback_chat_model_config = primary.model_copy(
            update={"credential_id": "other"},
        )
        resolve = self.service._access.resolve_credential
        resolve.side_effect = [None, HTTPException(status_code=404)]
        with self.assertRaises(HTTPException) as error:
            await self.service.pipeline_snapshot(self.session)
        self.assertEqual(error.exception.status_code, 404)
        self.assertEqual(
            resolve.await_args_list,
            [call("user-1", primary.credential_id), call("user-1", "other")],
        )

    async def test_ordinary_request_cannot_override_speech_in_metadata(
        self,
    ) -> None:
        """Only the explicit request mode selects server voice settings."""
        message = UserMsg(
            "user",
            "ordinary",
            metadata={
                "pipeline_chat_config": ChatModelSnapshot(
                    primary=self.session.config.chat_model_config.model_copy(
                        update={"model": "untrusted"},
                    ),
                ).model_dump(mode="json"),
                "pipeline_tts_config": _tts("untrusted").model_dump(
                    mode="json",
                ),
                REPLY_TTS_CONFIG: _tts("untrusted").model_dump(mode="json"),
            },
        )
        await chat(
            ChatRequest(
                agent_id="agent-1",
                session_id="session-1",
                input=message,
            ),
            user_id="user-1",
            storage=self.storage,
            chat_service=self.service,
            chat_run_registry=None,
            message_bus=self.bus,
        )
        items = await list_chat_inputs(self.bus, "session-1")
        self.assertEqual(len(items), 1)
        self.assertNotIn("pipeline_tts_config", items[0])
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        self.assertTrue(
            await queue.drain_chat_inputs(
                "user-1",
                "session-1",
                "agent-1",
            ),
        )
        self.create_tts.assert_not_awaited()
        self.validate.assert_not_awaited()

    async def test_deleted_submission_has_terminal_result(self) -> None:
        """Deleting a queued item settles only that exact submission."""
        scope = ("user-1", "session-1", "agent-1")
        items = []
        for submission in ("first", "second"):
            await _reserve(self.bus, submission, *scope)
            items.append(
                await enqueue_chat_input(
                    self.bus,
                    *scope,
                    UserMsg("user", "voice", id="shared"),
                    submission_id=submission,
                ),
            )
        unknown = {"state": "unknown", "reply_id": None}
        finished = {
            "state": "finished",
            "reply_id": None,
            "queue_item_id": items[0]["id"],
        }
        for _ in range(2):
            await delete_chat_input(self.bus, *scope, items[0]["id"])
            self.assertEqual(
                [
                    await self.service.input_result(*scope, mid, sub)
                    for mid, sub in (
                        ("shared", "first"),
                        (None, "first"),
                        ("other", "first"),
                        ("shared", "second"),
                    )
                ],
                [
                    finished,
                    finished,
                    unknown,
                    {**unknown, "queue_item_id": items[1]["id"]},
                ],
            )

    async def test_tts_factory_failure_preserves_text_and_cancel(self) -> None:
        """An invalid provider URL disables speech only for this reply."""
        config = TTSModelConfig(
            type="minimax_credential",
            credential_id="c",
            model="speech-2.8-hd",
            parameters={},
        )
        access = self.service._access
        access.resolve_credential.return_value = SimpleNamespace(
            user_id="user-1",
            data={
                "type": config.type,
                "api_key": "fake",
                "base_url": "https://example.invalid:bad",
            },
        )
        await validate_tts_model_config("user-1", config, access, self.storage)

        async def build(cfg: TTSModelConfig, snapshot: bool) -> tuple:
            return await build_reply_tts_model(
                "user-1",
                cfg,
                access,
                self.storage,
                use_snapshot=snapshot,
            )

        text = TextBlockDeltaEvent(reply_id="r", block_id="t", delta="Hello")

        async def reply(**_: object) -> AsyncGenerator:
            yield text

        inputs = {"inputs": [UserMsg("user", "hi", id="input")]}
        events = [
            event
            async for event in ChatTTSMiddleware(config, None, build).on_reply(
                MagicMock(),
                inputs,
                reply,
            )
        ]
        self.assertEqual(
            [(events[0].name, events[0].value), *events[1:]],
            [
                (
                    "tts_error",
                    {
                        "stage": "configuration",
                        "message_ids": ["input"],
                        "reply_id": None,
                    },
                ),
                text,
            ],
        )
        cancelled = AsyncMock(side_effect=asyncio.CancelledError)
        middleware = ChatTTSMiddleware(config, None, cancelled)
        with self.assertRaises(asyncio.CancelledError):
            await anext(middleware.on_reply(MagicMock(), inputs, reply))

    async def test_followup_in_same_run_uses_default(self) -> None:
        """An inbox followup cannot inherit the voice turn's settings."""
        middleware = ChatTTSMiddleware(
            _tts("voice"),
            _tts("ordinary"),
            lambda cfg, pinned: self.create_tts(None, cfg, pinned),
        )

        async def reply(**_: object) -> AsyncGenerator:
            yield ReplyStartEvent(
                session_id="s",
                reply_id="r",
                name="agent",
            )

        observed = []
        for _ in range(2):
            events = [
                event
                async for event in middleware.on_reply(
                    MagicMock(),
                    {},
                    reply,
                )
            ]
            observed.append(events[0].metadata)
        self.assertEqual(
            observed,
            [
                {REPLY_TTS_CONFIG: _tts("voice").model_dump(mode="json")},
                {REPLY_TTS_CONFIG: _tts("ordinary").model_dump(mode="json")},
            ],
        )

    def _configure_voice_profile(self) -> VoiceProfileRecord:
        """Exercise real profile validation with owner-scoped test storage."""
        config = TTSModelConfig(
            type="openai_credential",
            credential_id="c",
            model="gpt-4o-mini-tts",
            voice_profile_id="profile",
            parameters={"voice": "voice-old", "response_format": "wav"},
        )
        self.session.config.pipeline_voice_config.tts_model_config = config
        profile = VoiceProfileRecord(
            id="profile",
            user_id="user-1",
            data=VoiceProfileData(
                name="Voice",
                engine="openai_tts",
                credential_id="c",
                model=config.model,
                voice="voice-old",
            ),
        )
        self.storage.get_voice_profile = AsyncMock(return_value=profile)
        self.service._access.resolve_credential = AsyncMock(
            return_value=CredentialRecord(
                id="c",
                user_id="user-1",
                data={"type": "openai_credential", "api_key": "test"},
            ),
        )
        self.validate.side_effect = validate_tts_model_config
        return profile

    async def test_queued_and_resumed_speech_use_submitted_voice(self) -> None:
        """Exercise model construction after rebinding an accepted voice."""
        profile = self._configure_voice_profile()
        observed = []

        async def build(*args: Any, use_snapshot: bool) -> tuple:
            config, model = await build_reply_tts_model(
                *args,
                use_snapshot=use_snapshot,
            )
            self.assertIsNotNone(model)
            self.addAsyncCleanup(model.client.close)
            observed.append(
                (config.credential_id, model.model, model.parameters.voice),
            )
            return config, model

        self.create_tts.side_effect = build
        await chat(
            ChatRequest(
                agent_id="agent-1",
                session_id="session-1",
                input=UserMsg("user", "voice input", id="voice"),
                mode="pipeline_voice",
            ),
            user_id="user-1",
            storage=self.storage,
            chat_service=self.service,
            chat_run_registry=None,
            message_bus=self.bus,
        )
        profile.data.credential_id = "new-c"
        profile.data.model = "tts-1"
        profile.data.voice = "alloy"
        queue = ChatInputQueue(self.bus, self.storage, self.service)
        self.addAsyncCleanup(queue.close)
        await queue.drain_chat_inputs("user-1", "session-1", "agent-1")
        await self._run(
            UserConfirmResultEvent(reply_id="voice-reply", confirm_results=[]),
        )
        models, speech = await self.service.pipeline_snapshot(self.session)
        await self._run(
            UserMsg("user", "new input", id="new"),
            pipeline_chat_config=models,
            pipeline_tts_config=speech,
        )
        # Ordinary chat resolves the profile again on continuation.
        self.session.config.tts_model_config = (
            self.session.config.pipeline_voice_config.tts_model_config
        )
        await self._run(UserMsg("user", "ordinary", id="ordinary"))
        profile.data.voice = "nova"
        await self._run(
            UserConfirmResultEvent(
                reply_id="ordinary-reply",
                confirm_results=[],
            ),
        )
        old = ("c", "gpt-4o-mini-tts", {"id": "voice-old"})
        updated = ("new-c", "tts-1", "alloy")
        self.assertEqual(
            observed,
            [old, old, updated, updated, ("new-c", "tts-1", "nova")],
        )

    async def test_pipeline_follows_updated_voice_profile(self) -> None:
        """Submission refreshes bindings without weakening session writes."""
        for changes, parameters in (
            (
                {"voice": "voice-new"},
                {"voice": "voice-new", "response_format": "wav"},
            ),
            (
                {"credential_id": "new-c"},
                {"voice": "voice-old", "response_format": "wav"},
            ),
            ({"model": "tts-1", "voice": "alloy"}, {"voice": "alloy"}),
        ):
            with self.subTest(changes=changes):
                profile = self._configure_voice_profile()
                config = self.session.config.pipeline_voice_config
                before = config.tts_model_config.model_dump()
                profile.data = profile.data.model_copy(update=changes)
                access = self.service._access
                access.resolve_credential.return_value.id = (
                    profile.data.credential_id
                )
                models, speech = await self.service.pipeline_snapshot(
                    self.session,
                )
                self.assertEqual(
                    (models, speech.model_dump()),
                    (
                        ChatModelSnapshot(
                            primary=self.session.config.chat_model_config,
                        ),
                        {
                            **before,
                            "credential_id": profile.data.credential_id,
                            "model": profile.data.model,
                            "parameters": parameters,
                        },
                    ),
                )
                self.assertEqual(config.tts_model_config.model_dump(), before)
                self.storage.get_voice_profile.assert_awaited_once_with(
                    "user-1",
                    "profile",
                )
                self.assertEqual(
                    access.resolve_credential.await_args_list,
                    [
                        call("user-1", profile.data.credential_id),
                        call("user-1", "c"),
                    ],
                )
                with self.assertRaises(HTTPException) as error:
                    await validate_tts_model_config(
                        "user-1",
                        config.tts_model_config,
                        access,
                        self.storage,
                    )
                self.assertEqual(error.exception.status_code, 400)

    async def test_pipeline_rejects_invalid_current_profile(self) -> None:
        """Missing profiles and revoked credentials cannot use stale data."""
        for failure, status in (
            ("missing", 404),
            ("incomplete", 400),
            ("revoked", 404),
            ("shared", 403),
            ("parameters", 400),
        ):
            with self.subTest(failure=failure):
                profile = self._configure_voice_profile()
                access = self.service._access
                if failure == "missing":
                    self.storage.get_voice_profile.return_value = None
                elif failure == "incomplete":
                    profile.data.voice = None
                elif failure == "revoked":
                    access.resolve_credential.side_effect = HTTPException(404)
                elif failure == "shared":
                    access.resolve_credential.return_value.user_id = "other"
                else:
                    config = self.session.config.pipeline_voice_config
                    config.tts_model_config.parameters[
                        "response_format"
                    ] = "invalid"
                with self.assertRaises(HTTPException) as error:
                    await self.service.pipeline_snapshot(self.session)
                self.assertEqual(error.exception.status_code, status)

    async def test_pipeline_checks_resolved_audio_format(self) -> None:
        """Changing models drops obsolete parameters before the PCM guard."""
        profile = self._configure_voice_profile()
        config = self.session.config.pipeline_voice_config
        config.tts_model_config.parameters["response_format"] = "pcm"
        with self.assertRaises(HTTPException) as error:
            await self.service.pipeline_snapshot(self.session)
        self.assertEqual(error.exception.status_code, 422)
        profile.data.model = "tts-1"
        profile.data.voice = "alloy"
        _, speech = await self.service.pipeline_snapshot(self.session)
        self.assertEqual(speech.parameters, {"voice": "alloy"})
        self.assertEqual(
            config.tts_model_config.parameters,
            {
                "voice": "voice-old",
                "response_format": "pcm",
            },
        )

    async def test_missing_voice_and_raw_pcm_are_rejected(self) -> None:
        """Ordinary speech configuration never fills missing voice settings."""
        voice = self.session.config.pipeline_voice_config
        voice.tts_model_config.parameters["response_format"] = "pcm"
        for config in (voice, None, PipelineVoiceConfig()):
            with self.subTest(config=config):
                self.session.config.pipeline_voice_config = config
                self.session.config.tts_model_config = _tts("ordinary")
                with self.assertRaises(HTTPException) as error:
                    await self.service.pipeline_snapshot(self.session)
                self.assertEqual(error.exception.status_code, 422)
        self.validate.assert_not_awaited()

    def test_mode_defaults_and_continuation_validation(self) -> None:
        """Only fresh messages opt into pipeline speech."""
        request = {"agent_id": "a", "session_id": "s", "input": None}
        self.assertEqual(ChatRequest(**request).mode, "chat")
        with self.assertRaises(ValidationError):
            ChatRequest(**request, mode="pipeline_voice")

    async def test_patch_isolates_voice_and_validates_credentials(
        self,
    ) -> None:
        """The PATCH handler preserves omitted fields and honors null."""
        access = MagicMock()
        access.get_resource = AsyncMock()
        access.resolve_credential = AsyncMock(
            return_value=SimpleNamespace(
                data=OpenAICredential(api_key="test").model_dump(mode="json"),
                user_id="user-1",
            ),
        )

        async def save(**kwargs: object) -> SessionRecord:
            await asyncio.sleep(0)
            self.session.config = kwargs["config"]
            return self.session

        self.storage.upsert_session = AsyncMock(side_effect=save)

        async def update(body: dict) -> SessionRecord:
            return await update_session(
                "session-1",
                UpdateSessionRequest(**body),
                "agent-1",
                "user-1",
                self.storage,
                access,
                self.bus,
            )

        normal = _tts("tts-1").model_dump(mode="json")
        normal_chat = self.session.config.chat_model_config.model_copy(
            deep=True,
        )
        voice = self.session.config.pipeline_voice_config.model_dump(
            mode="json",
        )
        voice["tts_model_config"] = normal
        voice["chat_model_config"] = normal_chat.model_copy(
            update={"model": "voice", "parameters": {"temperature": 0.2}},
        ).model_dump(mode="json")
        await update({"tts_model_config": normal})
        saved = await update({"pipeline_voice_config": voice})
        self.assertEqual(saved.config.chat_model_config, normal_chat)
        self.assertEqual(
            {
                key: saved.config.model_dump(mode="json")[key]
                for key in (
                    "asr_model_config",
                    "tts_model_config",
                    "pipeline_voice_config",
                )
            },
            {
                "asr_model_config": None,
                "tts_model_config": normal,
                "pipeline_voice_config": voice,
            },
        )
        omitted = await update({"name": "renamed"})
        self.assertEqual(
            omitted.config.pipeline_voice_config.model_dump(mode="json"),
            voice,
        )
        profile = self._configure_voice_profile()
        profile.data.voice = "recloned"
        bound = self.session.config.pipeline_voice_config.model_dump()
        asr = {**bound["asr_model_config"], "model": "new-asr"}
        changes = {"asr_model_config": asr, "chat_model_config": None}
        await asyncio.gather(
            update({"pipeline_voice_config": {"asr_model_config": asr}}),
            update({"pipeline_voice_config": {"chat_model_config": None}}),
        )
        self.assertEqual(
            self.session.config.pipeline_voice_config.model_dump(),
            {**bound, **changes},
        )
        with self.assertRaises(HTTPException) as stale:
            edit = {"tts_model_config": bound["tts_model_config"]}
            await update({"pipeline_voice_config": edit})
        self.assertEqual(stale.exception.status_code, 400)
        cleared = await update({"pipeline_voice_config": None})
        self.assertEqual(
            {
                key: cleared.config.model_dump(mode="json")[key]
                for key in (
                    "asr_model_config",
                    "tts_model_config",
                    "pipeline_voice_config",
                )
            },
            {
                "asr_model_config": None,
                "tts_model_config": normal,
                "pipeline_voice_config": None,
            },
        )
        access.get_resource.side_effect = HTTPException(status_code=404)
        with self.assertRaises(HTTPException) as error:
            await update({"pipeline_voice_config": voice})
        self.assertEqual(error.exception.status_code, 404)
        self.assertIsNone(self.session.config.pipeline_voice_config)
