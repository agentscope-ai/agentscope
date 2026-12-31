# -*- coding: utf-8 -*-
"""A template test case."""
# pylint: disable=protected-access, too-many-public-methods
import asyncio
import hashlib
import json
import os
import tempfile
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, AsyncGenerator

from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import anyio
from utils import MockModel, AnyString

from agentscope.model import (
    ChatModelBase,
    ChatResponse,
    ChatUsage,
    FinishedReason,
    StructuredResponse,
)
from agentscope.model._base import _TokenEstimate
from agentscope.agent import Agent, ContextConfig, InjectionConfig
from agentscope.event import (
    ModelCallEndEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    ToolResultEndEvent,
)
from agentscope.exception import (
    ContentBlockedError,
    ModelGenerationError,
    StructuredOutputError,
)
from agentscope.formatter import (
    AnthropicChatFormatter,
    OpenAIResponseFormatter,
)
from agentscope.state import AgentState
from agentscope.message import (
    UserMsg,
    AssistantMsg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolCallState,
    ToolResultBlock,
    ToolResultState,
    HintBlock,
    Msg,
    DataBlock,
    Base64Source,
    URLSource,
    Usage,
)
from agentscope.tool import FunctionTool, Toolkit
from agentscope.workspace import LocalWorkspace


# A 1x1 transparent PNG image
_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB"
    "0C8AAAAASUVORK5CYII="
)


def _image_block(name: str) -> DataBlock:
    """Create a base64 image data block."""
    return DataBlock(
        source=Base64Source(data=_PNG_BASE64, media_type="image/png"),
        name=name,
    )


def _build_image_context() -> list[Msg]:
    """Build a context with 6 images located at the message top level (user
    and assistant), inside a tool result and inside a hint block, plus one
    audio block."""
    return [
        UserMsg(
            "User",
            [_image_block("img1"), TextBlock(type="text", text="hello")],
            id="1",
        ),
        AssistantMsg(
            "Friday",
            [
                ToolCallBlock(
                    type="tool_call",
                    id="call_1",
                    name="view",
                    input="{}",
                ),
                ToolResultBlock(
                    type="tool_result",
                    id="call_1",
                    name="view",
                    output=[
                        TextBlock(type="text", text="the image:"),
                        _image_block("img2"),
                    ],
                    state=ToolResultState.SUCCESS,
                ),
                HintBlock(
                    hint=[
                        TextBlock(type="text", text="a hint image:"),
                        _image_block("img3"),
                    ],
                ),
                _image_block("img4"),
            ],
            id="2",
        ),
        UserMsg(
            "User",
            [
                DataBlock(
                    source=Base64Source(data="AAAA", media_type="audio/wav"),
                ),
                DataBlock(
                    source=URLSource(
                        url="https://example.com/img5.png",
                        media_type="image/png",
                    ),
                    name="img5",
                ),
                _image_block("img6"),
            ],
            id="3",
        ),
    ]


class RecordingStructuredMockModel(MockModel):
    """A mock model that records the reasoning and compression calls."""

    def __init__(
        self,
        *args: Any,
        fail_structured_output_times: int = 0,
        force_compression_overflow: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the recording mock model."""
        super().__init__(*args, **kwargs)
        self.recorded_messages: list[list[Msg]] = []
        self.recorded_structured_messages: list[list[Msg]] = []
        self._fail_structured_output_times = fail_structured_output_times
        self._force_compression_overflow = force_compression_overflow
        self._compression_count_calls = 0

    async def count_tokens(
        self,
        messages: list[Msg],
        tools: list[dict] | None,
    ) -> int:
        """Force the overflow branch when counting compression messages."""
        is_compression_count = bool(
            tools
            and tools[0].get("function", {}).get("name")
            == "generate_structured_output",
        )
        if self._force_compression_overflow and is_compression_count:
            self._compression_count_calls += 1
            if self._compression_count_calls == 1:
                return self.context_size + 1
            return 1
        return await super().count_tokens(messages, tools)

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        *args: Any,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Record the reasoning call."""
        self.recorded_messages.append(list(messages))
        return await super()._call_api(model_name, messages, *args, **kwargs)

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: list[Msg],
        structured_model: Any,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Record the structured-output call and optionally fail first."""
        self.recorded_structured_messages.append(list(messages))
        if self._fail_structured_output_times > 0:
            self._fail_structured_output_times -= 1
            raise RuntimeError("simulated compression overflow")
        return await super()._call_api_with_structured_output(
            model_name,
            messages,
            structured_model,
            **kwargs,
        )


class FixedPathOffloader:
    """Return one stable offload path for reminder tests."""

    async def offload_context(
        self,
        session_id: str,
        msgs: list[Msg],
    ) -> str:
        """Return the fixed path without persisting test messages."""
        del session_id, msgs
        return "sessions/123/context.jsonl"


def _make_failing_compression_agent(
    summary: str = "",
    offloader: Any = None,
) -> tuple[Agent, RecordingStructuredMockModel]:
    """Build an agent whose summary generation fails once."""
    model = RecordingStructuredMockModel(
        context_size=100,
        fail_structured_output_times=1,
    )
    agent = Agent(
        name="Friday",
        system_prompt=_text("s", 20),
        model=model,
        context_config=ContextConfig(
            trigger_ratio=0.7,
            reserve_ratio=0.4,
        ),
        state=AgentState(
            session_id="123",
            summary=summary,
            context=[
                UserMsg(
                    "User",
                    _text("a", 30),
                    id="1",
                ),
                AssistantMsg(
                    "Friday",
                    _text("b", 10),
                    id="2",
                ),
                UserMsg(
                    "User",
                    _text("c", 10),
                    id="3",
                ),
            ],
        ),
        offloader=offloader,
        toolkit=Toolkit(),
    )
    return agent, model


def _make_usage_recording_compression_agent(
    last_msg_usage: Usage | None = None,
) -> Agent:
    """Build an agent whose compression model response includes usage."""
    model = MockModel(context_size=100)
    last_msg = UserMsg(
        "User",
        _text("c", 10),
        id="3",
    )
    last_msg.usage = last_msg_usage
    agent = Agent(
        name="Friday",
        system_prompt=_text("s", 20),
        model=model,
        context_config=ContextConfig(
            trigger_ratio=0.7,
            reserve_ratio=0.4,
        ),
        state=AgentState(
            session_id="123",
            context=[
                UserMsg(
                    "User",
                    _text("a", 30),
                    id="1",
                ),
                AssistantMsg(
                    "Friday",
                    _text("b", 10),
                    id="2",
                ),
                last_msg,
            ],
        ),
        toolkit=Toolkit(),
    )
    model.set_structured_response(
        StructuredResponse(
            content={
                "task_overview": "1",
                "current_state": "2",
                "important_discoveries": "3",
                "next_steps": "4",
                "context_to_preserve": "5",
            },
            usage=ChatUsage(
                input_tokens=123,
                output_tokens=45,
                time=0.1,
                cache_input_tokens=6,
                cache_creation_input_tokens=7,
            ),
        ),
    )
    return agent


def _has_instruction_hint(
    messages: list[Msg],
    instructions: HintBlock,
) -> bool:
    """Return True if messages contain instructions as an assistant hint."""
    for msg in messages:
        if msg.role != "assistant":
            continue
        for hint_block in msg.get_content_blocks("hint"):
            if hint_block.id == instructions.id:
                return hint_block.hint == instructions.hint
    return False


def _make_file_cache_compression_agent(context: list[Msg]) -> Agent:
    """Build a compression agent with a deterministic summary."""
    model = MockModel(
        context_size=500,
        mock_structured_response=StructuredResponse(
            content={
                "task_overview": "1",
                "current_state": "2",
                "important_discoveries": "3",
                "next_steps": "4",
                "context_to_preserve": "5",
            },
        ),
    )
    return Agent(
        name="Friday",
        system_prompt="Compress the conversation.",
        model=model,
        context_config=ContextConfig(trigger_ratio=0.7, reserve_ratio=0.6),
        state=AgentState(context=context),
        toolkit=Toolkit(),
    )


def _read_cache_pair(
    call_id: str,
    file_path: str,
    state: ToolResultState = ToolResultState.SUCCESS,
    output: str = "     1\tcontent",
    **parameters: Any,
) -> list[ToolCallBlock | ToolResultBlock]:
    """Create the call and result blocks for one completed Read."""
    return [
        ToolCallBlock(
            id=call_id,
            name="Read",
            input=json.dumps({"file_path": file_path, **parameters}),
            state=ToolCallState.FINISHED,
        ),
        ToolResultBlock(id=call_id, name="Read", output=output, state=state),
    ]


def _retained_tool_call_ids(agent: Agent) -> list[str]:
    """Return the tool call IDs in the compressed context in order."""
    return [
        block.id
        for msg in agent.state.context
        for block in msg.content
        if isinstance(block, ToolCallBlock)
    ]


def _thinking(block_id: str, size: int = 8, **kwargs: Any) -> ThinkingBlock:
    """Build a thinking block for split tests."""
    return ThinkingBlock(thinking="1" * size, id=block_id, **kwargs)


def _tool_result(call_id: str) -> ToolResultBlock:
    """Build a finished tool result block for split tests."""
    return ToolResultBlock(
        id=call_id,
        name="Read",
        output=[TextBlock(text="b" * 8)],
        state=ToolResultState.SUCCESS,
    )


def _tool_pair(call_id: str) -> list[ToolCallBlock | ToolResultBlock]:
    """Build a tool call and its finished result."""
    return [
        ToolCallBlock(id=call_id, name="Read", input="a" * 8),
        _tool_result(call_id),
    ]


def _make_split_agent(blocks: list[Any], *, old: bool = True) -> Agent:
    """Build an agent for boundary-split tests with an empty prompt."""
    ctx: list[Msg] = [UserMsg("User", "old", id="old")] if old else []
    ctx.append(AssistantMsg("Friday", blocks, id="reply-1"))
    agent = Agent(
        name="Friday",
        system_prompt="",
        model=MockModel(context_size=1_000),
        state=AgentState(session_id="think-split", context=ctx),
        toolkit=Toolkit(),
    )
    agent.state.reply_id = "reply-1"
    return agent


def _block_tags(msg: Msg) -> list[str]:
    """Return concise block labels preserving call/result distinction."""
    return [
        f"res:{b.id}" if isinstance(b, ToolResultBlock) else b.id
        for b in msg.content
    ]


class ContextCompressionTest(IsolatedAsyncioTestCase):
    """The template test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""

    async def test_split_long_history(self) -> None:
        """Avoid recounting every suffix of messages or tool blocks."""
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 10),
            model=MockModel(),
            toolkit=Toolkit(),
        )
        history = [UserMsg("User", _text("a", 1)) for _ in range(256)]
        blocks = _tool_pairs(256, 1)
        for context in (history, [AssistantMsg("Friday", blocks)]):
            agent.state.context = context
            with patch.object(
                _TokenEstimate,
                "add_text",
                autospec=True,
                side_effect=_TokenEstimate.add_text,
            ) as add_text:
                compressed, kept = await agent._split_context_for_compression(
                    110,
                    [],
                )
            # Each phase need only scan the prompt and candidate text once.
            scanned = sum(
                len(call.args[1]) for call in add_text.call_args_list
            )
            self.assertLessEqual(scanned, 2 * (10 + 256) * 4)
            if len(context) == 1:
                self.assertEqual(kept[0].content, blocks[-200:])
                self.assertEqual(compressed[0].content, blocks[:-200])
            else:
                self.assertEqual(kept, history[-100:])
                self.assertEqual(compressed, history[:-100])

    async def test_suffix_counts_match_joined_input(self) -> None:
        """Include schemas and preserve digit runs across non-text blocks."""
        from agentscope.model._base import _count_context_suffixes

        model = MockModel()
        prompt = [UserMsg("user", "summary 1")]
        tools = [{"type": "function", "function": {"name": "tool2"}}]
        tail = [UserMsg("user", "89")]
        blocks = [
            TextBlock(text="2"),
            _image_block("data"),
            ThinkingBlock(thinking="34"),
            HintBlock(hint=[TextBlock(text="5"), _image_block("hint")]),
            TextBlock(text=""),
            TextBlock(text="6\u67087"),
        ]
        counts = _count_context_suffixes(
            prompt,
            ([b] for b in reversed(blocks)),
            tail,
            tools,
        )
        for i in reversed(range(len(blocks))):
            msg = AssistantMsg("Friday", blocks[i:])
            self.assertEqual(
                next(counts),
                await model.count_tokens([*prompt, msg, *tail], tools),
            )

    async def test_split_custom_counter_order(self) -> None:
        """Custom counts can fall again after first crossing the budget."""
        agent = Agent(
            name="Friday",
            system_prompt="system",
            model=MockModel(),
            toolkit=Toolkit(),
        )
        history = [UserMsg("User", "hello") for _ in range(8)]
        agent.state.context = history
        sizes = []

        async def count(messages: list[Msg], tools: list[dict]) -> int:
            del tools
            size = len(messages) - 1
            sizes.append(size)
            return 11 if size == 3 else size

        agent.model.count_tokens = count
        compressed, kept = await agent._split_context_for_compression(10, [])
        self.assertEqual(sizes, [1, 2, 3, 3])
        self.assertEqual(compressed, history[:-2])
        self.assertEqual(kept, history[-2:])

    async def test_split_function(self) -> None:
        """The template test."""
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 60),
            model=MockModel(),
            context_config=ContextConfig(
                trigger_ratio=0.8,
                reserve_ratio=0.1,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 30),
                        id="1",
                    ),
                    AssistantMsg(
                        "Friday",
                        _text("b", 10),
                        id="2",
                    ),
                    UserMsg(
                        "User",
                        _text("c", 10),
                        id="3",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        # When the length of last two messages is exactly appropriate
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )

        self.assertListEqual(
            [_.id for _ in to_compress],
            ["1"],
        )
        self.assertListEqual(
            [_.id for _ in to_reserve],
            ["2", "3"],
        )

        # When one message is in the dividing line
        agent.state.context = [
            UserMsg("User", _text("b", 30), id="1"),
            AssistantMsg(
                "Friday",
                _text("c", 15),
                id="2",
            ),
            UserMsg("User", _text("c", 10), id="3"),
        ]

        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.id for _ in to_compress],
            ["1", "2"],
        )
        self.assertListEqual(
            [_.id for _ in to_reserve],
            ["3"],
        )

        # When compress all messages
        agent.state.context = [
            UserMsg("User", _text("b", 30), id="1"),
            AssistantMsg(
                "Friday",
                _text("c", 15),
                id="2",
            ),
            UserMsg("User", _text("c", 30), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.id for _ in to_compress],
            ["1", "2", "3"],
        )
        self.assertListEqual(
            [_.id for _ in to_reserve],
            [],
        )

        # When the boundary message has multiple blocks
        agent.state.context = [
            UserMsg("User", "".join(["a" for _ in range(30 * 4)]), id="1"),
            AssistantMsg(
                "Friday",
                [
                    TextBlock(
                        text="".join(["b" for _ in range(10 * 4)]),
                        id="b",
                    ),
                    TextBlock(
                        text="".join(["c" for _ in range(10 * 4)]),
                        id="c",
                    ),
                ],
                id="2",
            ),
            UserMsg("User", "".join(["d" for _ in range(10 * 4)]), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_compress],
            [
                {
                    "id": "1",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "a" * 120,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "b",
                            "text": "b" * 40,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_reserve],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": "c" * 40,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "d" * 40,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

        # When the boundary message has multiple blocks
        # Cannot leave any blocks
        agent.state.context = [
            UserMsg("User", "".join(["a" for _ in range(30 * 4)]), id="1"),
            AssistantMsg(
                "Friday",
                [
                    TextBlock(
                        text="".join(["b" for _ in range(10 * 4)]),
                        id="b",
                    ),
                    TextBlock(
                        text="".join(["c" for _ in range(15 * 4)]),
                        id="c",
                    ),
                ],
                id="2",
            ),
            UserMsg("User", "".join(["d" for _ in range(10 * 4)]), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_compress],
            [
                {
                    "id": "1",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "a" * 120,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "b",
                            "text": "b" * 40,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "id": "c",
                            "text": "c" * 60,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_reserve],
            [
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "d" * 40,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

        # Leave the last block of the boundary message
        agent.state.context = [
            UserMsg("User", "".join(["a" for _ in range(30 * 4)]), id="1"),
            AssistantMsg(
                "Friday",
                [
                    TextBlock(
                        text="".join(["b" for _ in range(10 * 4)]),
                        id="b",
                    ),
                    TextBlock(
                        text="".join(["c" for _ in range(5 * 4)]),
                        id="c",
                    ),
                ],
                id="2",
            ),
            UserMsg("User", "".join(["d" for _ in range(10 * 4)]), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_compress],
            [
                {
                    "id": "1",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "a" * 120,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "b",
                            "text": "b" * 40,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_reserve],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "c",
                            "text": "c" * 20,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "d" * 40,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

        # Leave all the blocks
        agent.state.context = [
            UserMsg("User", "".join(["a" for _ in range(30 * 4)]), id="1"),
            AssistantMsg(
                "Friday",
                [
                    TextBlock(
                        text="".join(["b" for _ in range(5 * 4)]),
                        id="b",
                    ),
                    TextBlock(
                        text="".join(["c" for _ in range(5 * 4)]),
                        id="c",
                    ),
                ],
                id="2",
            ),
            UserMsg("User", "".join(["d" for _ in range(10 * 4)]), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_compress],
            [
                {
                    "id": "1",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "a" * 120,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_reserve],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "b",
                            "text": "b" * 20,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "id": "c",
                            "text": "c" * 20,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "d" * 40,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

        # Leave all the messages
        agent.state.context = [
            AssistantMsg(
                "Friday",
                [
                    TextBlock(
                        text="".join(["b" for _ in range(5 * 4)]),
                        id="b",
                    ),
                    TextBlock(
                        text="".join(["c" for _ in range(5 * 4)]),
                        id="c",
                    ),
                ],
                id="2",
            ),
            UserMsg("User", "".join(["d" for _ in range(10 * 4)]), id="3"),
        ]
        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=80,
            tools=[],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_compress],
            [],
        )
        self.assertListEqual(
            [_.model_dump() for _ in to_reserve],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "b",
                            "text": "b" * 20,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "id": "c",
                            "text": "c" * 20,
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "d" * 40,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

    async def test_split_multi_tool_pairs_reaches_stable_boundary(
        self,
    ) -> None:
        """The boundary is rechecked after moving an unmatched result."""
        agent = Agent(
            name="Friday",
            system_prompt="",
            model=MockModel(context_size=1_000),
            state=AgentState(
                session_id="multi-tool-compression",
                context=[
                    UserMsg("User", "old" * 80, id="old-user"),
                    AssistantMsg(
                        "Friday",
                        [
                            ToolCallBlock(
                                id="tc1",
                                name="first_tool",
                                input=json.dumps({"value": "a" * 80}),
                            ),
                            ToolCallBlock(
                                id="tc2",
                                name="second_tool",
                                input=json.dumps({"value": "b" * 80}),
                            ),
                            ToolResultBlock(
                                id="tc1",
                                name="first_tool",
                                output=[
                                    TextBlock(text="first result " * 8),
                                ],
                                state=ToolResultState.SUCCESS,
                            ),
                            ToolResultBlock(
                                id="tc2",
                                name="second_tool",
                                output=[
                                    TextBlock(text="second result " * 8),
                                ],
                                state=ToolResultState.SUCCESS,
                            ),
                            TextBlock(
                                text="Both tools completed.",
                                id="final-text",
                            ),
                        ],
                        id="multi-tool-msg",
                    ),
                    UserMsg(
                        "User",
                        "latest question",
                        id="latest-user",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        to_compress, to_reserve = await agent._split_context_for_compression(
            to_reserved_tokens=86,
            tools=[],
        )

        self.assertListEqual(
            [msg.model_dump() for msg in to_compress],
            [
                {
                    "id": "old-user",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "old" * 80,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "multi-tool-msg",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "tc1",
                            "type": "tool_call",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "name": "first_tool",
                            "input": json.dumps({"value": "a" * 80}),
                            "state": "pending",
                            "suggested_rules": [],
                        },
                        {
                            "id": "tc2",
                            "type": "tool_call",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "name": "second_tool",
                            "input": json.dumps({"value": "b" * 80}),
                            "state": "pending",
                            "suggested_rules": [],
                        },
                        {
                            "id": "tc1",
                            "type": "tool_result",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "name": "first_tool",
                            "output": [
                                {
                                    "id": AnyString(),
                                    "type": "text",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                    "text": "first result " * 8,
                                },
                            ],
                            "state": "success",
                            "metadata": {},
                        },
                        {
                            "id": "tc2",
                            "type": "tool_result",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "name": "second_tool",
                            "output": [
                                {
                                    "id": AnyString(),
                                    "type": "text",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                    "text": "second result " * 8,
                                },
                            ],
                            "state": "success",
                            "metadata": {},
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )
        self.assertListEqual(
            [msg.model_dump() for msg in to_reserve],
            [
                {
                    "id": "multi-tool-msg",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": "final-text",
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "Both tools completed.",
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "latest-user",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": "latest question",
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

    async def test_context_compression(self) -> None:
        """Test the context compression logic."""
        model = MockModel(context_size=100)
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 20),
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.7,
                reserve_ratio=0.4,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 30),
                        id="1",
                    ),
                    AssistantMsg(
                        "Friday",
                        _text("b", 10),
                        id="2",
                    ),
                    UserMsg(
                        "User",
                        _text("c", 10),
                        id="3",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
            ),
        )

        await agent.compress_context()

        self.assertEqual(
            agent.state.summary,
            """<system-info>Here is a summary of your previous work
# Task Overview
1

# Current State
2

# Important Discoveries
3

# Next Steps
4

# Context to Preserve
5</system-info>""",
        )

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("b", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("c", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
            ],
        )

    async def test_context_compression_clears_evicted_read_cache(self) -> None:
        """Read cache is cleared when its Read block is compressed out."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("content\n")

            model = MockModel(context_size=100)
            agent = Agent(
                name="Friday",
                system_prompt=_text("s", 20),
                model=model,
                context_config=ContextConfig(
                    trigger_ratio=0.7,
                    reserve_ratio=0.4,
                ),
                state=AgentState(
                    session_id="123",
                    context=[
                        AssistantMsg(
                            "Friday",
                            [
                                ToolCallBlock(
                                    id="read-call-1",
                                    name="Read",
                                    input=json.dumps(
                                        {"file_path": file_path},
                                    ),
                                ),
                            ],
                            id="1",
                        ),
                        UserMsg(
                            "User",
                            _text("b", 30),
                            id="2",
                        ),
                        UserMsg(
                            "User",
                            _text("c", 10),
                            id="3",
                        ),
                    ],
                ),
                toolkit=Toolkit(),
            )
            await agent.state.tool_context.cache_file(
                file_path=file_path,
                lines=["content\n"],
            )
            self.assertIsNotNone(
                await agent.state.tool_context.get_cache(file_path),
            )

            model.set_structured_response(
                StructuredResponse(
                    content={
                        "task_overview": "1",
                        "current_state": "2",
                        "important_discoveries": "3",
                        "next_steps": "4",
                        "context_to_preserve": "5",
                    },
                ),
            )

            await agent.compress_context()

            self.assertIsNone(
                await agent.state.tool_context.get_cache(file_path),
            )

    async def test_context_compression_keeps_reserved_read_cache(
        self,
    ) -> None:
        """Read cache is kept when the same file is still read in context."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("content\n")

            # Leave room for platform-specific paths in the reserved call.
            model = MockModel(context_size=1000)
            agent = Agent(
                name="Friday",
                system_prompt=_text("s", 20),
                model=model,
                context_config=ContextConfig(
                    trigger_ratio=0.7,
                    reserve_ratio=0.6,
                ),
                state=AgentState(
                    session_id="123",
                    context=[
                        AssistantMsg(
                            "Friday",
                            [
                                ToolCallBlock(
                                    id="read-call-1",
                                    name="Read",
                                    input=json.dumps(
                                        {"file_path": file_path},
                                    ),
                                ),
                            ],
                            id="1",
                        ),
                        UserMsg(
                            "User",
                            _text("b", 800),
                            id="2",
                        ),
                        AssistantMsg(
                            "Friday",
                            [
                                ToolCallBlock(
                                    id="read-call-2",
                                    name="Read",
                                    input=json.dumps(
                                        {"file_path": file_path},
                                    ),
                                ),
                            ],
                            id="3",
                        ),
                    ],
                ),
                toolkit=Toolkit(),
            )
            await agent.state.tool_context.cache_file(
                file_path=file_path,
                lines=["content\n"],
            )

            model.set_structured_response(
                StructuredResponse(
                    content={
                        "task_overview": "1",
                        "current_state": "2",
                        "important_discoveries": "3",
                        "next_steps": "4",
                        "context_to_preserve": "5",
                    },
                ),
            )

            await agent.compress_context()

            self.assertEqual([msg.id for msg in agent.state.context], ["3"])
            self.assertIsNotNone(
                await agent.state.tool_context.get_cache(file_path),
            )

    async def test_context_compression_clears_failed_read_cache(self) -> None:
        """A failed Read cannot preserve the cache from an evicted Read."""
        file_path = "/test.txt"
        failure_cases: list[tuple[ToolResultState, str, dict[str, int]]] = [
            (
                ToolResultState.ERROR,
                "Error: offset must be at least 1, got: 0.",
                {"offset": 0},
            ),
            (ToolResultState.DENIED, "Permission denied.", {}),
            (ToolResultState.INTERRUPTED, "Read interrupted.", {}),
        ]
        for (state, output, args), split in product(
            failure_cases,
            (False, True),
        ):
            with self.subTest(state=state, split=split):
                failed_read = _read_cache_pair(
                    "failed-read",
                    file_path,
                    state,
                    output,
                    **args,
                )
                if split:
                    replies = [
                        AssistantMsg("Friday", [block])
                        for block in failed_read
                    ]
                else:
                    replies = [AssistantMsg("Friday", failed_read)]
                agent = _make_file_cache_compression_agent(
                    [
                        AssistantMsg(
                            "Friday",
                            _read_cache_pair("evicted-read", file_path),
                        ),
                        UserMsg("User", "x" * 1600),
                        *replies,
                    ],
                )
                cache = agent.state.tool_context
                await cache.cache_file(file_path, ["content\n"], mtime=1.0)
                self.assertIsNotNone(
                    await cache.get_cache(file_path, mtime=1.0),
                )

                await agent.compress_context()

                self.assertEqual(
                    _retained_tool_call_ids(agent),
                    ["failed-read"],
                )
                self.assertEqual(
                    agent.state.context[-1].get_content_blocks("tool_result"),
                    [failed_read[1]],
                )
                self.assertIsNone(
                    await cache.get_cache(file_path, mtime=1.0),
                )

    async def test_context_compression_ignores_unrelated_read_results(
        self,
    ) -> None:
        """A failed result cannot invalidate a different turn or agent."""
        path = "/test.txt"
        call, result = _read_cache_pair("shared", path, ToolResultState.ERROR)
        for later in (
            [UserMsg("User", "Next turn"), AssistantMsg("Friday", [result])],
            [AssistantMsg("Other", [result])],
        ):
            with self.subTest(sender=later[-1].name):
                agent = _make_file_cache_compression_agent(
                    [
                        UserMsg("User", "x" * 1600),
                        AssistantMsg("Friday", [call]),
                        *later,
                    ],
                )
                cache = agent.state.tool_context
                await cache.cache_file(path, ["content\n"], mtime=1.0)

                await agent.compress_context()

                self.assertEqual(_retained_tool_call_ids(agent), ["shared"])
                self.assertIsNotNone(await cache.get_cache(path, mtime=1.0))

    async def test_context_compression_pairs_reused_read_ids(self) -> None:
        """A result belongs to its own call even when IDs recur in context."""
        failed_path = "/failed.txt"
        good_path = "/good.txt"
        bare_path = "/bare.txt"
        denied = ToolResultState.DENIED
        bare_read = ToolCallBlock(
            id="reused",
            name="Read",
            input=json.dumps({"file_path": bare_path}),
        )
        agent = _make_file_cache_compression_agent(
            [
                AssistantMsg(
                    "Friday",
                    _read_cache_pair("evicted-read", failed_path),
                ),
                UserMsg("User", "x" * 1600),
                AssistantMsg(
                    "Friday",
                    [
                        *_read_cache_pair("reused", good_path),
                        *_read_cache_pair(
                            "reused",
                            failed_path,
                            denied,
                            "Permission denied.",
                        ),
                        *_read_cache_pair(
                            "retry",
                            good_path,
                            denied,
                            "Permission denied.",
                        ),
                    ],
                ),
                UserMsg("User", "Check another file."),
                AssistantMsg("Friday", [bare_read]),
            ],
        )
        cache = agent.state.tool_context
        for path in (failed_path, good_path, bare_path):
            await cache.cache_file(path, ["content\n"], mtime=1.0)

        await agent.compress_context()

        self.assertEqual(
            _retained_tool_call_ids(agent),
            ["reused", "reused", "retry", "reused"],
        )
        self.assertEqual(
            {entry.file_path for entry in cache.read_file_cache},
            {good_path, bare_path},
        )

    async def test_context_compression_keeps_reserved_write_cache(
        self,
    ) -> None:
        """Only a successful reserved Write preserves its file's cache."""
        state = AgentState()

        def file_call(
            name: str,
            path: str,
            call_id: str,
            result: ToolResultState = ToolResultState.SUCCESS,
        ) -> list[ToolCallBlock | ToolResultBlock]:
            args = {"file_path": path}
            if name == "Write":
                args["content"] = "new content"
            return [
                ToolCallBlock(id=call_id, name=name, input=json.dumps(args)),
                ToolResultBlock(
                    id=call_id,
                    name=name,
                    output="",
                    state=result,
                ),
            ]

        evicted = "/evicted.txt"
        written = "/written.txt"
        interrupted = "/interrupted.txt"
        state.context = [
            AssistantMsg(
                "Friday",
                [
                    *file_call("Write", evicted, "old-write"),
                    *file_call("Read", interrupted, "old-read"),
                ],
            ),
            UserMsg("User", "x" * 1600),
            AssistantMsg(
                "Friday",
                [
                    *file_call("Write", written, "new-write"),
                    *_read_cache_pair(
                        "failed-read",
                        written,
                        ToolResultState.DENIED,
                        "Permission denied.",
                    ),
                    *file_call(
                        "Write",
                        interrupted,
                        "interrupted-write",
                        ToolResultState.INTERRUPTED,
                    ),
                ],
            ),
        ]
        for path, content in (
            (evicted, "new content"),
            (written, "new content"),
            (interrupted, "original"),
        ):
            await state.tool_context.cache_file(path, [content], mtime=1.0)

        model = MockModel(context_size=500)
        agent = Agent(
            name="Friday",
            system_prompt="Compress the conversation.",
            model=model,
            context_config=ContextConfig(trigger_ratio=0.7, reserve_ratio=0.6),
            state=state,
            toolkit=Toolkit(),
        )
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
            ),
        )

        await agent.compress_context()

        self.assertEqual(
            [
                call.id
                for msg in agent.state.context
                for call in msg.content
                if isinstance(call, ToolCallBlock)
            ],
            ["new-write", "failed-read", "interrupted-write"],
        )
        self.assertEqual(
            [
                (entry.file_path, entry.lines)
                for entry in agent.state.tool_context.read_file_cache
            ],
            [(written, ["new content"])],
        )

    async def test_context_compression_clears_unreferenced_read_cache(
        self,
    ) -> None:
        """Read cache is cleared when no reserved Read references it."""
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.txt")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write("content\n")

            model = MockModel(context_size=100)
            agent = Agent(
                name="Friday",
                system_prompt=_text("s", 20),
                model=model,
                context_config=ContextConfig(
                    trigger_ratio=0.7,
                    reserve_ratio=0.4,
                ),
                state=AgentState(
                    session_id="123",
                    context=[
                        UserMsg(
                            "User",
                            _text("b", 60),
                            id="1",
                        ),
                        UserMsg(
                            "User",
                            _text("c", 30),
                            id="2",
                        ),
                    ],
                ),
                toolkit=Toolkit(),
            )
            await agent.state.tool_context.cache_file(
                file_path=file_path,
                lines=["content\n"],
            )

            model.set_structured_response(
                StructuredResponse(
                    content={
                        "task_overview": "1",
                        "current_state": "2",
                        "important_discoveries": "3",
                        "next_steps": "4",
                        "context_to_preserve": "5",
                    },
                ),
            )

            await agent.compress_context()

            self.assertIsNone(
                await agent.state.tool_context.get_cache(file_path),
            )

    async def test_context_compression_injects_instructions_as_hint(
        self,
    ) -> None:
        """Instructions are injected as a HintBlock only for compression."""
        model = RecordingStructuredMockModel(context_size=100)
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 20),
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.7,
                reserve_ratio=0.4,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 30),
                        id="1",
                    ),
                    AssistantMsg(
                        "Friday",
                        _text("b", 10),
                        id="2",
                    ),
                    UserMsg(
                        "User",
                        _text("c", 10),
                        id="3",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
            ),
        )
        instructions = HintBlock(
            hint="Keep user requirements and file paths.",
            source="user",
        )

        await agent.compress_context(instructions=instructions)

        self.assertEqual(len(model.recorded_structured_messages), 1)
        self.assertTrue(
            _has_instruction_hint(
                model.recorded_structured_messages[0],
                instructions,
            ),
        )
        self.assertFalse(
            any(msg.get_content_blocks("hint") for msg in agent.state.context),
        )

    async def test_context_compression_resolves_current_time_placeholder(
        self,
    ) -> None:
        """The compression prompt reaches the model with the injection time."""
        model = RecordingStructuredMockModel(
            context_size=100,
            fail_structured_output_times=1,
            force_compression_overflow=True,
        )
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 20),
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.7,
                reserve_ratio=0.4,
                compression_prompt="Now is {current_time}. Keep {braces}.",
            ),
            injection_config=InjectionConfig(
                timezone="Asia/Shanghai",
                time_format="%Y-%m-%d %H:%M",
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 30),
                        id="1",
                    ),
                    AssistantMsg(
                        "Friday",
                        _text("b", 10),
                        id="2",
                    ),
                    UserMsg(
                        "User",
                        _text("c", 10),
                        id="3",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
            ),
        )

        # The first call fails under overflow, so the retry path runs too
        with patch("agentscope.agent._agent.datetime") as mock_datetime:
            mock_datetime.now.return_value = datetime(2026, 7, 1, 12, 0)
            await agent.compress_context()

        self.assertListEqual(
            [
                msgs[-1].get_text_content()
                for msgs in model.recorded_structured_messages
            ],
            [
                "Now is 2026-07-01 12:00 (Asia/Shanghai). Keep {braces}.",
                "Now is 2026-07-01 12:00 (Asia/Shanghai). Keep {braces}.",
            ],
        )

    async def test_context_compression_overflow_retry_keeps_instructions(
        self,
    ) -> None:
        """Overflow retry preserves instructions when rebuilding messages."""
        model = RecordingStructuredMockModel(
            context_size=100,
            fail_structured_output_times=1,
            force_compression_overflow=True,
        )
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 20),
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.7,
                reserve_ratio=0.4,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 30),
                        id="1",
                    ),
                    AssistantMsg(
                        "Friday",
                        _text("b", 10),
                        id="2",
                    ),
                    UserMsg(
                        "User",
                        _text("c", 10),
                        id="3",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )

        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
            ),
        )
        instructions = HintBlock(
            hint="Keep the user's original success criteria.",
            source="user",
        )

        await agent.compress_context(instructions=instructions)

        self.assertEqual(len(model.recorded_structured_messages), 2)
        self.assertTrue(
            _has_instruction_hint(
                model.recorded_structured_messages[-1],
                instructions,
            ),
        )

    async def test_compression_tool_compresses_below_hard_threshold(
        self,
    ) -> None:
        """The tool compresses at the ratio where it is recommended, which is
        below the hard compression threshold."""
        model = RecordingStructuredMockModel(context_size=500)
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "task",
                    "current_state": "complete",
                    "important_discoveries": "none",
                    "next_steps": "None",
                    "context_to_preserve": "none",
                },
            ),
        )
        agent = Agent(
            name="Friday",
            system_prompt="You are helpful.",
            model=model,
            # Above the tool's 250-token trigger and below the 450-token
            # automatic compression threshold.
            context_config=ContextConfig(
                trigger_ratio=0.9,
                reserve_ratio=0.3,
                context_buffer_ratio=0.4,
                compression_tool_enabled=True,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg("User", _text("x", 20), id=str(index))
                    for index in range(8)
                ],
            ),
            toolkit=Toolkit(),
        )

        self.assertDictEqual(
            (await agent._compress_context_tool()).model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": "Context compressed successfully.",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": ToolResultState.SUCCESS,
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )
        self.assertIn("# Current State\ncomplete", agent.state.summary)

    async def test_compression_tool_reports_split_first_message(self) -> None:
        """A split may preserve both the message count and the summary."""
        for previous in ("", "complete"):
            with self.subTest(previous=previous):
                # Only the last block fits in the default 10% reserve.
                large = TextBlock(text="a" * 10_000)
                keep = TextBlock(text="keep")
                agent = Agent(
                    name="Friday",
                    system_prompt="You are helpful.",
                    model=MockModel(
                        context_size=4096,
                        mock_structured_response=StructuredResponse(
                            content={"current_state": "complete"},
                        ),
                    ),
                    context_config=ContextConfig(
                        compression_tool_enabled=True,
                        summary_template="{current_state}",
                    ),
                    state=AgentState(
                        summary=previous,
                        context=[UserMsg("User", [large, keep])],
                    ),
                )

                chunk = await agent._compress_context_tool()

                self.assertEqual(
                    [msg.content for msg in agent.state.context],
                    [[keep]],
                )
                self.assertEqual(agent.state.summary, "complete")
                self.assertEqual(chunk.state, ToolResultState.SUCCESS)
                self.assertEqual(
                    [block.text for block in chunk.content],
                    ["Context compressed successfully."],
                )

    async def test_compression_tool_skips_small_context(self) -> None:
        """The tool leaves a context below the recommended ratio untouched,
        so that a spontaneous call doesn't lose details for nothing."""
        model = RecordingStructuredMockModel(context_size=500)
        agent = Agent(
            name="Friday",
            system_prompt="You are helpful.",
            model=model,
            # Below the tool's 250-token trigger.
            context_config=ContextConfig(
                trigger_ratio=0.9,
                reserve_ratio=0.3,
                context_buffer_ratio=0.4,
                compression_tool_enabled=True,
            ),
            state=AgentState(
                session_id="123",
                context=[UserMsg("User", _text("a", 20), id="1")],
            ),
            toolkit=Toolkit(),
        )

        self.assertDictEqual(
            (await agent._compress_context_tool()).model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": "The context is not long enough to compress, "
                        "so it remains unchanged.",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": ToolResultState.SUCCESS,
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )
        self.assertEqual(agent.state.summary, "")
        self.assertListEqual(
            [msg.id for msg in agent.state.context],
            ["1"],
        )
        self.assertListEqual(model.recorded_structured_messages, [])

    @staticmethod
    def _make_compression_tool_agent() -> Agent:
        """Request compression during acting, below the automatic threshold."""
        model = RecordingStructuredMockModel(context_size=500, stream=False)
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "task",
                    "current_state": "phase complete",
                    "important_discoveries": "none",
                    "next_steps": "continue",
                    "context_to_preserve": "none",
                },
            ),
        )
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="compress-1",
                            name="CompressContext",
                            input="{}",
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="done")],
                    is_last=True,
                ),
            ],
        )
        return Agent(
            name="Friday",
            system_prompt="You are helpful.",
            model=model,
            toolkit=Toolkit(),
            # Above the tool's 250-token trigger and below the 450-token
            # automatic compression threshold.
            context_config=ContextConfig(
                trigger_ratio=0.9,
                reserve_ratio=0.3,
                context_buffer_ratio=0.4,
                compression_tool_enabled=True,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg("User", _text("x", 20), id=str(index))
                    for index in range(8)
                ],
            ),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_compression_tool_propagates_failure(self) -> None:
        """A failed summary must stop the reply before another model call."""
        for error in (
            ModelGenerationError(
                "pending",
                provider="openai",
                reason="in_progress",
                fallback_allowed=False,
            ),
            ModelGenerationError(
                "partial",
                provider="openai",
                reason="server_error",
                retryable=True,
                partial_output=True,
            ),
            ContentBlockedError("blocked", requires_review=True),
        ):
            agent = self._make_compression_tool_agent()
            events = []
            with self.subTest(error=str(error)), patch.object(
                agent.model,
                "_call_api_with_structured_output",
                new=AsyncMock(side_effect=error),
            ) as summary:
                with self.assertRaises(type(error)) as caught:
                    async for event in agent.reply_stream(
                        UserMsg("User", "continue"),
                    ):
                        events.append(event)
                self.assertIs(caught.exception, error)
                summary.assert_awaited_once()
                self.assertEqual(agent.model.cnt, 1)
                self.assertEqual(
                    [
                        (event.tool_call_id, event.state)
                        for event in events
                        if isinstance(event, ToolResultEndEvent)
                    ],
                    [("compress-1", ToolResultState.INTERRUPTED)],
                )
                self.assertEqual(
                    [
                        event.finished_reason
                        for event in events
                        if isinstance(event, ReplyEndEvent)
                    ],
                    ["error"],
                )
                self.assertEqual(
                    [
                        (block.id, block.state)
                        for msg in agent.state.context
                        for block in msg.content
                        if isinstance(block, ToolResultBlock)
                    ],
                    [("compress-1", ToolResultState.INTERRUPTED)],
                )

    async def test_compression_tool_keeps_its_call_result_pair(self) -> None:
        """Compression invoked during acting preserves its own tool call."""
        agent = self._make_compression_tool_agent()
        result = await agent.reply(UserMsg("User", "continue"))

        self.assertEqual(result.get_text_content(), "done")
        self.assertIn("# Current State\nphase complete", agent.state.summary)
        self.assertListEqual(
            [
                type(block)
                for msg in agent.state.context
                for block in msg.content
                if isinstance(block, (ToolCallBlock, ToolResultBlock))
                and block.id == "compress-1"
            ],
            [ToolCallBlock, ToolResultBlock],
        )

    async def test_compression_tool_keeps_its_thinking(self) -> None:
        """The next model call gets the reasoning behind CompressContext."""
        agent = self._make_compression_tool_agent()
        model = agent.model
        assert isinstance(model, RecordingStructuredMockModel)
        thinking = _thinking("th", signature="sig")
        model.mock_chat_responses[0].content.insert(0, thinking)

        await agent.reply(UserMsg("User", "continue"))

        (summary,) = model.recorded_structured_messages
        self.assertEqual([m for m in summary if m.role == "assistant"], [])
        _, resumed = model.recorded_messages
        self.assertEqual(
            _block_tags(resumed[-1])[:3],
            ["th", "compress-1", "res:compress-1"],
        )
        self.assertEqual(
            resumed[-1].get_content_blocks("thinking"),
            [thinking],
        )

    async def test_compression_tool_skips_fully_reserved_reply(self) -> None:
        """Do not rewrite the summary when the active call pins everything."""
        agent = self._make_compression_tool_agent()
        model = agent.model
        assert isinstance(model, RecordingStructuredMockModel)
        call = model.mock_chat_responses[0].content[0]
        reply = AssistantMsg("Friday", [_thinking("th", 800), call])
        agent.state.reply_id = reply.id
        agent.state.context = [reply]
        agent.state.summary = "previous summary"
        agent.offloader = AsyncMock()

        await agent._compress_context_tool()

        self.assertEqual(model.recorded_structured_messages, [])
        agent.offloader.offload_context.assert_not_awaited()
        self.assertEqual(agent.state.summary, "previous summary")
        self.assertEqual(agent.state.context, [reply])

    async def test_split_keeps_unfinished_call_before_its_earlier_pair(
        self,
    ) -> None:
        """A finished pair after an unfinished call must not drag the
        unfinished call into the compressed part."""
        agent = Agent(
            name="Friday",
            system_prompt="You are helpful.",
            model=MockModel(context_size=100),
            toolkit=Toolkit(),
            state=AgentState(
                session_id="123",
                context=[
                    AssistantMsg(
                        "Friday",
                        [
                            ToolCallBlock(id="a", name="Read", input="{}"),
                            ToolCallBlock(
                                id="compress-1",
                                name="CompressContext",
                                input="{}",
                            ),
                            ToolResultBlock(
                                id="a",
                                name="Read",
                                output=[TextBlock(text="content")],
                            ),
                        ],
                        id="reply-1",
                    ),
                ],
            ),
        )
        agent.state.reply_id = "reply-1"

        (
            msgs_to_compress,
            msgs_to_reserve,
        ) = await agent._split_context_for_compression(1, [])

        self.assertListEqual(msgs_to_compress, [])
        self.assertListEqual(
            [
                (type(block).__name__, block.id)
                for msg in msgs_to_reserve
                for block in msg.content
            ],
            [
                ("ToolCallBlock", "a"),
                ("ToolCallBlock", "compress-1"),
                ("ToolResultBlock", "a"),
            ],
        )

    async def test_split_keeps_thinking_paired_at_boundary(self) -> None:
        """Token split boundaries keep thinking blocks with their responses."""
        agent = _make_split_agent(
            [
                _thinking("th1", signature="sig-1"),
                *_tool_pair("tc1"),
                _thinking("th2", signature="sig-2"),
                *_tool_pair("tc2"),
                _thinking("th3", signature="sig-3"),
                TextBlock(text="e" * 8, id="final"),
            ],
        )
        comp, res = await agent._split_context_for_compression(8, [])
        self.assertEqual([msg.id for msg in comp], ["old", "reply-1"])
        self.assertEqual(
            _block_tags(comp[-1]),
            ["th1", "tc1", "res:tc1", "th2", "tc2", "res:tc2"],
        )
        self.assertEqual(_block_tags(res[0]), ["th3", "final"])
        self.assertLessEqual(await agent.model.count_tokens(res, []), 8)

        # Consecutive visible and redacted thinking blocks move together.
        redacted = _make_split_agent(
            [
                _thinking("th1", signature="sig-1"),
                _thinking("rd1", 0, redacted_thinking_data="enc1"),
                *_tool_pair("tc1"),
                _thinking("th2", 12, signature="sig-2"),
                _thinking("rd2", 0, redacted_thinking_data="enc2"),
                *_tool_pair("tc2"),
                TextBlock(text="e" * 8, id="final"),
            ],
        )
        r_comp, r_res = await redacted._split_context_for_compression(6, [])
        self.assertEqual(
            _block_tags(r_comp[-1]),
            ["th1", "rd1", "tc1", "res:tc1", "th2", "rd2", "tc2", "res:tc2"],
        )
        self.assertEqual(_block_tags(r_res[0]), ["final"])
        self.assertLessEqual(await redacted.model.count_tokens(r_res, []), 6)

    async def test_split_acting_keeps_thinking_with_unfinished_calls(
        self,
    ) -> None:
        """Acting splits keep leading thinking blocks with unfinished calls."""
        acting = _make_split_agent(
            [
                _thinking("th1", signature="sig-1", reasoning_item_id="rs-1"),
                _thinking("rd1", 0, redacted_thinking_data="enc1"),
                *_tool_pair("tc1"),
                _thinking(
                    "th2",
                    12,
                    signature="sig-2",
                    reasoning_item_id="rs-2",
                ),
                _thinking("rd2", 0, redacted_thinking_data="enc2"),
                ToolCallBlock(id="tc-unf", name="Read", input="c" * 8),
            ],
        )
        comp, res = await acting._split_context_for_compression(1, [])
        self.assertEqual(
            _block_tags(comp[-1]),
            ["th1", "rd1", "tc1", "res:tc1"],
        )
        self.assertEqual(_block_tags(res[0]), ["th2", "rd2", "tc-unf"])

        # Provider formatters see paired thinking/reasoning in both halves.
        comp_msgs = comp + [UserMsg("user", "Summarize")]
        anth = AnthropicChatFormatter()
        for msg in await anth.format(comp_msgs):
            if msg["role"] == "assistant":
                self.assertTrue(
                    {b["type"] for b in msg["content"]}
                    - {"thinking", "redacted_thinking"},
                )
        anth_res = [b["type"] for b in (await anth.format(res))[0]["content"]]
        self.assertIn("thinking", anth_res[: anth_res.index("tool_use")])

        oai = OpenAIResponseFormatter()
        items = await oai.format(comp_msgs)
        for idx, item in enumerate(items):
            if item.get("type") == "reasoning":
                self.assertLess(idx + 1, len(items))
                self.assertNotEqual(
                    items[idx + 1].get("type"),
                    "function_call_output",
                )
                self.assertNotEqual(items[idx + 1].get("role"), "user")
        oai_res = [item.get("type") for item in await oai.format(res)]
        self.assertLess(
            oai_res.index("reasoning"),
            oai_res.index("function_call"),
        )

        # Parallel finished and unfinished calls share their leading thinking.
        parallel = _make_split_agent(
            [
                _thinking("th1", signature="sig-1"),
                ToolCallBlock(id="tc-a", name="Read", input="a" * 8),
                ToolCallBlock(id="tc-unf", name="Read", input="b" * 8),
                _tool_result("tc-a"),
            ],
        )
        p_comp, p_res = await parallel._split_context_for_compression(1, [])
        self.assertEqual([msg.id for msg in p_comp], ["old"])
        self.assertEqual(
            _block_tags(p_res[0]),
            ["th1", "tc-a", "tc-unf", "res:tc-a"],
        )

    async def test_split_orphan_tool_result_with_unfinished_call(self) -> None:
        """Orphan tool results beside unfinished calls never crash or loop."""
        cases = (
            (
                [
                    _thinking("th1", signature="sig-1"),
                    ToolCallBlock(id="tc-unf", name="Read", input="a" * 8),
                    _tool_result("orphan"),
                ],
                ["th1", "tc-unf", "res:orphan"],
            ),
            (
                [
                    ToolCallBlock(id="tc-a", name="Read", input="a" * 8),
                    _tool_result("orphan"),
                    ToolCallBlock(id="tc-unf", name="Read", input="c" * 8),
                    _tool_result("tc-a"),
                ],
                ["tc-a", "res:orphan", "tc-unf", "res:tc-a"],
            ),
        )
        for blocks, expected in cases:
            agent = _make_split_agent(blocks, old=False)
            comp, res = await agent._split_context_for_compression(1, [])
            self.assertEqual(comp, [])
            self.assertEqual(_block_tags(res[0]), expected)

    async def test_compression_tool_registration_tracks_config(self) -> None:
        """The compression tool is exposed only when it's enabled, and the
        same instance is kept across replies for a stable schema."""
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                model = MockModel(stream=False)
                model.set_responses(
                    [
                        ChatResponse(
                            content=[TextBlock(text="done")],
                            is_last=True,
                        ),
                        ChatResponse(
                            content=[TextBlock(text="done again")],
                            is_last=True,
                        ),
                    ],
                )
                toolkit = Toolkit()
                agent = Agent(
                    name="Friday",
                    system_prompt="You are helpful.",
                    model=model,
                    toolkit=toolkit,
                    context_config=ContextConfig(
                        compression_tool_enabled=enabled,
                    ),
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )

                await agent.reply(UserMsg("User", "hello"))
                tool = await toolkit.get_tool("CompressContext")
                self.assertEqual(tool is not None, enabled)

                if enabled:
                    await agent.reply(UserMsg("User", "hello again"))
                    self.assertIs(
                        await toolkit.get_tool("CompressContext"),
                        tool,
                    )

    async def test_max_image_num_without_offloader(self) -> None:
        """The oldest images exceeding the limit are dropped and replaced by
        hints without path information when no offloader is provided."""
        agent = Agent(
            name="Friday",
            system_prompt="You're a helpful assistant.",
            model=MockModel(context_size=100000),
            context_config=ContextConfig(max_image_num=2),
            state=AgentState(session_id="123", context=_build_image_context()),
            toolkit=Toolkit(),
        )

        # The token count is far below the trigger threshold, so only the
        # image limitation takes effect
        await agent.compress_context()

        expected = [
            {
                "name": "User",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "<system-reminder>The image named 'img1' is "
                            "removed to free up context "
                            "space.</system-reminder>"
                        ),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "text",
                        "text": "hello",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "role": "user",
                "id": "1",
                "metadata": {},
                "created_at": AnyString(),
                "usage": None,
                "finished_at": AnyString(),
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "name": "Friday",
                "content": [
                    {
                        "type": "tool_call",
                        "id": "call_1",
                        "name": "view",
                        "input": "{}",
                        "state": "pending",
                        "suggested_rules": [],
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "tool_result",
                        "id": "call_1",
                        "name": "view",
                        "output": [
                            {
                                "type": "text",
                                "text": "the image:",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "text",
                                "text": (
                                    "<system-reminder>The image named 'img2' "
                                    "is removed to free up context "
                                    "space.</system-reminder>"
                                ),
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "state": "success",
                        "metadata": {},
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "hint",
                        "hint": [
                            {
                                "type": "text",
                                "text": "a hint image:",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "text",
                                "text": (
                                    "<system-reminder>The image named 'img3' "
                                    "is removed to free up context "
                                    "space.</system-reminder>"
                                ),
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "id": AnyString(),
                        "source": None,
                        "created_at": AnyString(),
                        "finished_at": AnyString(),
                    },
                    {
                        "type": "hint",
                        "hint": (
                            "<system-reminder>The image named 'img4' is "
                            "removed to free up context "
                            "space.</system-reminder>"
                        ),
                        "id": AnyString(),
                        "source": None,
                        "created_at": AnyString(),
                        "finished_at": AnyString(),
                    },
                ],
                "role": "assistant",
                "id": "2",
                "metadata": {},
                "created_at": AnyString(),
                "usage": None,
                "finished_at": None,
                "finished_reason": None,
                "structured_output": None,
                "error": None,
            },
            {
                "name": "User",
                "content": [
                    {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "base64",
                            "data": "AAAA",
                            "media_type": "audio/wav",
                        },
                        "name": None,
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "url",
                            "url": "https://example.com/img5.png",
                            "media_type": "image/png",
                        },
                        "name": "img5",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": AnyString(),
                        "source": {
                            "type": "base64",
                            "data": _PNG_BASE64,
                            "media_type": "image/png",
                        },
                        "name": "img6",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "role": "user",
                "id": "3",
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
            [_.model_dump() for _ in agent.state.context],
            expected,
        )

        # Calling again should be a no-op
        await agent.compress_context()
        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            expected,
        )

    async def test_max_image_num_with_offloader(self) -> None:
        """The oldest images exceeding the limit are offloaded and replaced
        by hints recording the offloaded path when an offloader is
        provided; URL images keep their original URL."""
        with tempfile.TemporaryDirectory() as workdir:
            agent = Agent(
                name="Friday",
                system_prompt="You're a helpful assistant.",
                model=MockModel(context_size=100000),
                context_config=ContextConfig(max_image_num=1),
                state=AgentState(
                    session_id="123",
                    context=_build_image_context(),
                ),
                toolkit=Toolkit(),
                offloader=LocalWorkspace(workdir=workdir),
            )

            await agent.compress_context()

            # All the base64 images share the same content, thus the same
            # offloaded path
            rel = "data/" + hashlib.sha256(_PNG_BASE64.encode()).hexdigest()
            url = f"workspace:///{rel}.png"
            self.assertTrue(
                os.path.exists(os.path.join(workdir, rel + ".png")),
            )

            self.assertListEqual(
                [_.model_dump() for _ in agent.state.context],
                [
                    {
                        "name": "User",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "<system-reminder>The image named 'img1' "
                                    "is offloaded into "
                                    + url
                                    + ", you can refer to it when "
                                    "needed.</system-reminder>"
                                ),
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "text",
                                "text": "hello",
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "role": "user",
                        "id": "1",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": AnyString(),
                        "finished_reason": None,
                        "structured_output": None,
                        "error": None,
                    },
                    {
                        "name": "Friday",
                        "content": [
                            {
                                "type": "tool_call",
                                "id": "call_1",
                                "name": "view",
                                "input": "{}",
                                "state": "pending",
                                "suggested_rules": [],
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "tool_result",
                                "id": "call_1",
                                "name": "view",
                                "output": [
                                    {
                                        "type": "text",
                                        "text": "the image:",
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                    {
                                        "type": "text",
                                        "text": (
                                            "<system-reminder>The image named "
                                            "'img2' is offloaded into "
                                            + url
                                            + ", you can refer to it when "
                                            "needed.</system-reminder>"
                                        ),
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                ],
                                "state": "success",
                                "metadata": {},
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "hint",
                                "hint": [
                                    {
                                        "type": "text",
                                        "text": "a hint image:",
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                    {
                                        "type": "text",
                                        "text": (
                                            "<system-reminder>The image named "
                                            "'img3' is offloaded into "
                                            + url
                                            + ", you can refer to it when "
                                            "needed.</system-reminder>"
                                        ),
                                        "id": AnyString(),
                                        "created_at": AnyString(),
                                        "finished_at": None,
                                    },
                                ],
                                "id": AnyString(),
                                "source": None,
                                "created_at": AnyString(),
                                "finished_at": AnyString(),
                            },
                            {
                                "type": "hint",
                                "hint": (
                                    "<system-reminder>The image named 'img4' "
                                    "is offloaded into "
                                    + url
                                    + ", you can refer to it when "
                                    "needed.</system-reminder>"
                                ),
                                "id": AnyString(),
                                "source": None,
                                "created_at": AnyString(),
                                "finished_at": AnyString(),
                            },
                        ],
                        "role": "assistant",
                        "id": "2",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": None,
                        "finished_reason": None,
                        "structured_output": None,
                        "error": None,
                    },
                    {
                        "name": "User",
                        "content": [
                            {
                                "type": "data",
                                "id": AnyString(),
                                "source": {
                                    "type": "base64",
                                    "data": "AAAA",
                                    "media_type": "audio/wav",
                                },
                                "name": None,
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "text",
                                "text": (
                                    "<system-reminder>The image named 'img5' "
                                    "is offloaded into "
                                    "https://example.com/img5.png, you can "
                                    "refer to it when needed."
                                    "</system-reminder>"
                                ),
                                "id": AnyString(),
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                            {
                                "type": "data",
                                "id": AnyString(),
                                "source": {
                                    "type": "base64",
                                    "data": _PNG_BASE64,
                                    "media_type": "image/png",
                                },
                                "name": "img6",
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "role": "user",
                        "id": "3",
                        "metadata": {},
                        "created_at": AnyString(),
                        "usage": None,
                        "finished_at": AnyString(),
                        "finished_reason": None,
                        "structured_output": None,
                        "error": None,
                    },
                ],
            )

    async def test_max_image_num_default(self) -> None:
        """The default limit is 5, so only the oldest image is removed for a
        context with 6 images."""
        agent = Agent(
            name="Friday",
            system_prompt="You're a helpful assistant.",
            model=MockModel(context_size=100000),
            state=AgentState(session_id="123", context=_build_image_context()),
            toolkit=Toolkit(),
        )
        self.assertEqual(agent.context_config.max_image_num, 5)

        await agent.compress_context()

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "name": "User",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "<system-reminder>The image named 'img1' is "
                                "removed to free up context "
                                "space.</system-reminder>"
                            ),
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "type": "text",
                            "text": "hello",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "role": "user",
                    "id": "1",
                    "metadata": {},
                    "created_at": AnyString(),
                    "usage": None,
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
                {
                    "name": "Friday",
                    "content": [
                        {
                            "type": "tool_call",
                            "id": "call_1",
                            "name": "view",
                            "input": "{}",
                            "state": "pending",
                            "suggested_rules": [],
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "type": "tool_result",
                            "id": "call_1",
                            "name": "view",
                            "output": [
                                {
                                    "type": "text",
                                    "text": "the image:",
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                                {
                                    "type": "data",
                                    "id": AnyString(),
                                    "source": {
                                        "type": "base64",
                                        "data": _PNG_BASE64,
                                        "media_type": "image/png",
                                    },
                                    "name": "img2",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                            ],
                            "state": "success",
                            "metadata": {},
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "type": "hint",
                            "hint": [
                                {
                                    "type": "text",
                                    "text": "a hint image:",
                                    "id": AnyString(),
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                                {
                                    "type": "data",
                                    "id": AnyString(),
                                    "source": {
                                        "type": "base64",
                                        "data": _PNG_BASE64,
                                        "media_type": "image/png",
                                    },
                                    "name": "img3",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                },
                            ],
                            "id": AnyString(),
                            "source": None,
                            "created_at": AnyString(),
                            "finished_at": AnyString(),
                        },
                        {
                            "type": "data",
                            "id": AnyString(),
                            "source": {
                                "type": "base64",
                                "data": _PNG_BASE64,
                                "media_type": "image/png",
                            },
                            "name": "img4",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "role": "assistant",
                    "id": "2",
                    "metadata": {},
                    "created_at": AnyString(),
                    "usage": None,
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
                {
                    "name": "User",
                    "content": [
                        {
                            "type": "data",
                            "id": AnyString(),
                            "source": {
                                "type": "base64",
                                "data": "AAAA",
                                "media_type": "audio/wav",
                            },
                            "name": None,
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "type": "data",
                            "id": AnyString(),
                            "source": {
                                "type": "url",
                                "url": "https://example.com/img5.png",
                                "media_type": "image/png",
                            },
                            "name": "img5",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                        {
                            "type": "data",
                            "id": AnyString(),
                            "source": {
                                "type": "base64",
                                "data": _PNG_BASE64,
                                "media_type": "image/png",
                            },
                            "name": "img6",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "role": "user",
                    "id": "3",
                    "metadata": {},
                    "created_at": AnyString(),
                    "usage": None,
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                },
            ],
        )

    async def test_context_compression_records_usage(self) -> None:
        """The compression usage is recorded on the last retained message."""
        agent = _make_usage_recording_compression_agent()

        await agent.compress_context()

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("b", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("c", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": {
                        "input_tokens": 123,
                        "output_tokens": 45,
                        "cache_input_tokens": 6,
                        "cache_creation_input_tokens": 7,
                    },
                },
            ],
        )

    async def test_context_compression_accumulates_usage(self) -> None:
        """The compression usage is added to the existing message usage."""
        agent = _make_usage_recording_compression_agent(
            Usage(
                input_tokens=10,
                output_tokens=20,
                cache_input_tokens=3,
                cache_creation_input_tokens=4,
            ),
        )

        await agent.compress_context()

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "id": "2",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("b", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": None,
                },
                {
                    "id": "3",
                    "created_at": AnyString(),
                    "finished_at": AnyString(),
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "User",
                    "role": "user",
                    "content": [
                        {
                            "id": AnyString(),
                            "text": _text("c", 10),
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "metadata": {},
                    "usage": {
                        "input_tokens": 133,
                        "output_tokens": 65,
                        "cache_input_tokens": 9,
                        "cache_creation_input_tokens": 11,
                    },
                },
            ],
        )

    async def test_context_compression_without_reserved_context(self) -> None:
        """The compression usage is carried by an empty message when the
        whole context is compressed."""
        model = MockModel(context_size=100)
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", 20),
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.7,
                reserve_ratio=0.4,
            ),
            state=AgentState(
                session_id="123",
                context=[
                    UserMsg(
                        "User",
                        _text("a", 55),
                        id="1",
                    ),
                ],
            ),
            toolkit=Toolkit(),
        )
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
                usage=ChatUsage(
                    input_tokens=123,
                    output_tokens=45,
                    time=0.1,
                ),
            ),
        )

        # A reserve ratio above the trigger ratio compresses the whole context
        await agent.compress_context(
            ContextConfig(trigger_ratio=0.7, reserve_ratio=0.89),
        )

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "id": agent.state.reply_id,
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [],
                    "metadata": {},
                    "usage": {
                        "input_tokens": 123,
                        "output_tokens": 45,
                        "cache_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            ],
        )

    async def test_context_compression_preserves_current_reply_usage(
        self,
    ) -> None:
        """Compression preserves usage from a fully compressed reply."""
        model = MockModel(context_size=100)
        agent = Agent(
            name="Friday",
            system_prompt="hi",
            model=model,
            context_config=ContextConfig(
                trigger_ratio=0.5,
                reserve_ratio=0.4,
            ),
            injection_config=InjectionConfig(inject_runtime_state=False),
            toolkit=Toolkit(),
        )
        agent.state.reply_id = "current-reply"
        agent.state.context = [
            AssistantMsg(
                "Friday",
                [TextBlock(text="x" * 1000)],
                id="current-reply",
                usage=Usage(
                    input_tokens=80,
                    output_tokens=40,
                    cache_input_tokens=5,
                    cache_creation_input_tokens=2,
                ),
            ),
        ]
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "1",
                    "current_state": "2",
                    "important_discoveries": "3",
                    "next_steps": "4",
                    "context_to_preserve": "5",
                },
                usage=ChatUsage(
                    input_tokens=10,
                    output_tokens=5,
                    time=0.1,
                    cache_input_tokens=1,
                    cache_creation_input_tokens=1,
                ),
            ),
        )

        await agent.compress_context()

        self.assertListEqual(
            [_.model_dump() for _ in agent.state.context],
            [
                {
                    "id": "current-reply",
                    "created_at": AnyString(),
                    "finished_at": None,
                    "finished_reason": None,
                    "structured_output": None,
                    "error": None,
                    "name": "Friday",
                    "role": "assistant",
                    "content": [],
                    "metadata": {},
                    "usage": {
                        "input_tokens": 90,
                        "output_tokens": 45,
                        "cache_input_tokens": 6,
                        "cache_creation_input_tokens": 3,
                    },
                },
            ],
        )

    async def test_length_limited_summary_preserves_original_context(
        self,
    ) -> None:
        """Keep the original messages when the summary is truncated."""
        agent, model = _make_failing_compression_agent()
        agent.context_config.compression_fallback_to_truncation = False
        before = agent.state.model_copy(deep=True)
        summary = {
            key: "partial"
            for key in agent.context_config.summary_schema["properties"]
        }
        truncated = ChatResponse(
            is_last=True,
            finished_reason=FinishedReason.LENGTH,
            content=[
                ToolCallBlock(
                    id="t",
                    name="generate_structured_output",
                    input=json.dumps(summary)[:-2],
                ),
            ],
        )
        model.stream = False
        with patch.object(
            type(model),
            "_call_api_with_structured_output",
            ChatModelBase._call_api_with_structured_output,
        ), patch.object(
            model,
            "_call_api",
            new=AsyncMock(return_value=truncated),
        ), self.assertRaises(
            StructuredOutputError,
        ):
            await agent.compress_context()
        self.assertEqual(agent.state, before)

    async def test_summary_failure_truncates_context(self) -> None:
        """Summary failures fall back to lossy context truncation."""
        agent, _ = _make_failing_compression_agent()
        expected_state = agent.state.model_copy(deep=True)
        expected_state.retain_authorization(expected_state.context[:1])
        expected_state.context = expected_state.context[1:]
        expected_state.summary = (
            "<system-info>Some earlier messages were truncated for limited "
            "context.</system-info>"
        )

        await agent.compress_context()

        self.assertEqual(agent.state, expected_state)

    async def test_no_replay_or_truncation_on_stop(self) -> None:
        """Never discard history on interruption or a non-replayable error."""
        cases = (
            ("pending", ModelGenerationError),
            ("partial", ModelGenerationError),
            ("filtered", StructuredOutputError),
            ("cancelled", asyncio.CancelledError),
        )
        for (case, expected), overflow, via_tool in product(
            cases,
            (False, True),
            (False, True),
        ):
            agent, model = _make_failing_compression_agent()
            before = agent.state.model_copy(deep=True)
            schema = agent.context_config.summary_schema
            raw = ChatResponse(
                content=[
                    ToolCallBlock(
                        id="t",
                        name="generate_structured_output",
                        input=json.dumps(
                            dict.fromkeys(schema["required"], "summary"),
                        ),
                    ),
                ],
                is_last=True,
                finished_reason=FinishedReason.CONTENT_FILTER
                if case == "filtered"
                else FinishedReason.INTERRUPTED,
            )
            error = ModelGenerationError(
                case,
                provider="openai",
                reason="in_progress" if case == "pending" else "server_error",
                partial_output=case == "partial",
                retryable=case == "partial",
                fallback_allowed=case != "pending",
            )
            model.stream = False
            with (
                self.subTest(
                    overflow=overflow,
                    case=case,
                    tool=via_tool,
                ),
                patch.object(
                    model,
                    "count_tokens",
                    new=AsyncMock(return_value=200 if overflow else 95),
                ),
                patch.object(
                    agent,
                    "_split_context_for_compression",
                    new=AsyncMock(
                        return_value=(before.context[:1], before.context[1:]),
                    ),
                ),
                patch.object(
                    type(model),
                    "_call_api_with_structured_output",
                    ChatModelBase._call_api_with_structured_output,
                ),
                patch.object(
                    model,
                    "_call_api",
                    new=AsyncMock(
                        side_effect=error
                        if expected is ModelGenerationError
                        else None,
                        return_value=raw,
                    ),
                ) as call,
            ):
                with self.assertRaises(expected):
                    if via_tool:
                        await agent._compress_context_tool()
                    else:
                        await agent.compress_context()
                self.assertEqual((call.await_count, agent.state), (1, before))

    async def test_content_block_stops_compression(self) -> None:
        """Stop errors survive every compression entry and failure path."""
        cases = product(
            ("requires_review", "partial_output"),
            ((False, False), (True, False), (True, True)),
            (False, True),
            (False, True),
        )
        for flag, (overflow, retry), via_tool, truncate in cases:
            with self.subTest(
                flag=flag,
                overflow=overflow,
                retry=retry,
                via_tool=via_tool,
                truncate=truncate,
            ):
                agent, model = _make_failing_compression_agent()
                agent.context_config.compression_fallback_to_truncation = (
                    truncate
                )
                expected_state = agent.state.model_copy(deep=True)
                error = ContentBlockedError("blocked", **{flag: True})
                errors = (
                    [RuntimeError("temporary failure"), error]
                    if retry
                    else [error]
                )
                with (
                    patch.object(
                        model,
                        "count_tokens",
                        new=AsyncMock(return_value=200 if overflow else 95),
                    ),
                    patch.object(
                        agent,
                        "_split_context_for_compression",
                        new=AsyncMock(
                            return_value=(
                                agent.state.context[:1],
                                agent.state.context[1:],
                            ),
                        ),
                    ),
                    patch.object(
                        model,
                        "_call_api_with_structured_output",
                        new=AsyncMock(side_effect=errors),
                    ) as call,
                ):
                    with self.assertRaises(ContentBlockedError) as caught:
                        if via_tool:
                            await agent._compress_context_tool()
                        else:
                            await agent.compress_context()

                self.assertEqual(
                    (caught.exception, call.await_count, agent.state),
                    (error, len(errors), expected_state),
                )

    async def test_summary_failure_raises_without_truncation_fallback(
        self,
    ) -> None:
        """Without the truncation fallback, a failed summary raises and
        leaves the context untouched."""
        agent, _ = _make_failing_compression_agent()
        agent.context_config.compression_fallback_to_truncation = False
        expected_state = agent.state.model_copy(deep=True)

        with self.assertRaisesRegex(
            RuntimeError,
            "simulated compression overflow",
        ):
            await agent.compress_context()

        self.assertEqual(agent.state, expected_state)

    async def test_repeated_cancellation_finishes_compression(self) -> None:
        """Keep the context update protected after multiple interruptions."""
        agent, _ = _make_failing_compression_agent(
            offloader=FixedPathOffloader(),
        )
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def clear_cache(_messages: list[Msg]) -> None:
            """Pause between offloading and publishing the updated context."""
            cleanup_started.set()
            await release_cleanup.wait()

        with patch.object(
            agent,
            "_clear_unreserved_read_cache",
            side_effect=clear_cache,
        ):
            compression = asyncio.create_task(agent.compress_context())
            try:
                await asyncio.wait_for(cleanup_started.wait(), timeout=2)
                compression.cancel()
                await asyncio.sleep(0)
                compression.cancel()
                await asyncio.sleep(0)
            finally:
                release_cleanup.set()
                with self.assertRaises(asyncio.CancelledError):
                    await compression

        self.assertIn("sessions/123/context.jsonl", agent.state.summary)
        self.assertNotIn("1", [msg.id for msg in agent.state.context])

    async def test_cancel_scope_waits_for_compression_without_spinning(
        self,
    ) -> None:
        """One scope cancellation should suspend until cleanup finishes."""
        agent, _ = _make_failing_compression_agent(
            offloader=FixedPathOffloader(),
        )
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()

        async def clear_cache(_messages: list[Msg]) -> None:
            cleanup_started.set()
            await release_cleanup.wait()

        async def compress(*, task_status: anyio.abc.TaskStatus) -> None:
            task_status.started(asyncio.current_task())
            with self.assertRaises(asyncio.CancelledError):
                await agent.compress_context()
            self.assertIn("sessions/123/context.jsonl", agent.state.summary)
            self.assertEqual(
                [msg.id for msg in agent.state.context],
                ["2", "3"],
            )

        with patch.object(agent, "_clear_unreserved_read_cache", clear_cache):
            async with anyio.create_task_group() as group:
                worker = await group.start(compress)
                try:
                    await asyncio.wait_for(cleanup_started.wait(), timeout=2)
                    group.cancel_scope.cancel()
                    with anyio.CancelScope(shield=True):
                        # Allow repeated cancellation deliveries while the
                        # update is paused, independent of wall-clock time.
                        for _ in range(12):
                            await asyncio.sleep(0)
                        self.assertLessEqual(worker.cancelling(), 1)
                finally:
                    release_cleanup.set()

    async def test_offload_reminder_is_not_duplicated(self) -> None:
        """Repeated fallback preserves one reminder for a stable path."""
        reminder = (
            "<system-reminder>The compressed context is offloaded to "
            "'sessions/123/context.jsonl', you can refer to it when "
            "needed.</system-reminder>"
        )
        agent, _ = _make_failing_compression_agent(
            summary=reminder,
            offloader=FixedPathOffloader(),
        )
        expected_state = agent.state.model_copy(deep=True)
        expected_state.context = []
        expected_state.retain_authorization(agent.state.context)

        await agent.compress_context()

        self.assertEqual(agent.state, expected_state)

    async def asyncTearDown(self) -> None:
        """The async teardown method."""


def _text(char: str, n_tokens: int) -> str:
    """Build a text that is estimated as the given number of tokens."""
    return char * 4 * n_tokens


def _tool_pairs(n_pairs: int, n_tokens: int) -> list:
    """Build tool call/result pairs, each result with the given tokens."""
    return [
        block
        for index in range(n_pairs)
        for block in (
            ToolCallBlock(id=f"call_{index}", name="read", input=""),
            ToolResultBlock(
                id=f"call_{index}",
                name="read",
                output=_text("r", n_tokens),
                state=ToolResultState.SUCCESS,
            ),
        )
    ]


class ReserveLatestRequestTest(IsolatedAsyncioTestCase):
    """The context compression keeps the user's latest request.

    All cases use a context size of 1000 tokens and the default ratios: the
    compression triggers at 800 tokens, reserves 100 tokens, and keeps the
    request as long as the compressed context is below 600 tokens.
    """

    def _make_agent(
        self,
        context: list[Msg],
        system_tokens: int = 10,
        tools: list | None = None,
    ) -> tuple[Agent, RecordingStructuredMockModel]:
        """Build an agent with the given context and a recording model."""
        model = RecordingStructuredMockModel(context_size=1000)
        model.set_structured_response(
            StructuredResponse(
                content={
                    "task_overview": "task",
                    "current_state": "state",
                    "important_discoveries": "none",
                    "next_steps": "none",
                    "context_to_preserve": "none",
                },
            ),
        )
        agent = Agent(
            name="Friday",
            system_prompt=_text("s", system_tokens),
            model=model,
            toolkit=Toolkit(tools=tools or []),
            state=AgentState(session_id="123", context=context),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        return agent, model

    @staticmethod
    def _set_summary(
        model: RecordingStructuredMockModel,
        n_tokens_per_field: int,
    ) -> None:
        """Make the model write a summary with the given field size."""
        model.set_structured_response(
            StructuredResponse(
                content={
                    key: _text("x", n_tokens_per_field)
                    for key in [
                        "task_overview",
                        "current_state",
                        "important_discoveries",
                        "next_steps",
                        "context_to_preserve",
                    ]
                },
            ),
        )

    @staticmethod
    def _ids(messages: list[Msg]) -> list[str]:
        """Get the message ids."""
        return [msg.id for msg in messages]

    async def test_tabular_history_triggers_compression(self) -> None:
        """Summarize CSV and space-aligned tables before the next request."""
        for name, text in (
            ("csv", "12,34,56,78,90\n" * 950),
            ("aligned", "alpha  bravo  delta  gamma\n" * 1960),
        ):
            with self.subTest(name=name):
                agent, model = self._make_agent(
                    [UserMsg("User", text, id=name)],
                )
                model.context_size = 16384
                response = ChatResponse(
                    content=[TextBlock(text="OK")],
                    is_last=True,
                )
                model.set_responses([response])

                await agent.reply(UserMsg("User", "Continue", id="request"))

                summaries = model.recorded_structured_messages
                self.assertEqual(
                    [self._ids(m[1:-1]) for m in summaries],
                    [[name]],
                )
                self.assertEqual(
                    [self._ids(m[2:]) for m in model.recorded_messages],
                    [["request"]],
                )

    async def test_compression_keeps_finalization_hint_after_thinking(
        self,
    ) -> None:
        """A thinking-only step must not consume the next reasoning hint."""
        agent, model = self._make_agent([])
        agent.react_config.max_iters = 1
        model.set_responses(
            [
                ChatResponse(content=[_thinking("th", 3200)], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )

        await agent.reply(UserMsg("User", "finish"))

        (summary,) = model.recorded_structured_messages
        self.assertEqual(
            [b for m in summary for b in m.get_content_blocks("hint")],
            [],
        )
        _, resumed = model.recorded_messages
        (hint,) = resumed[-1].get_content_blocks("hint")
        self.assertIn("Do not call any tools", hint.hint)

    async def test_request_is_kept_when_fixed_input_fills_reserve(
        self,
    ) -> None:
        """The request reaches the model although the system prompt alone
        takes more than the reserved tokens."""
        agent, model = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 700), id="old_2"),
            ],
            system_tokens=120,
        )
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="Mimi")], is_last=True)],
        )

        await agent.reply(UserMsg("User", "my question", id="request"))

        # The request is summarized with the older messages, and kept as well
        self.assertEqual(len(model.recorded_structured_messages), 1)
        self.assertListEqual(
            self._ids(model.recorded_structured_messages[0][1:-1]),
            ["old_1", "old_2", "request"],
        )
        # The model input is the system prompt, the summary and the request
        self.assertEqual(len(model.recorded_messages), 1)
        self.assertListEqual(
            [msg.role for msg in model.recorded_messages[0]],
            ["system", "user", "user"],
        )
        self.assertEqual(
            model.recorded_messages[0][-1].get_text_content(),
            "my question",
        )

    async def test_request_is_in_every_step_of_a_long_reply(self) -> None:
        """The request stays in the model input of every step, although the
        tool results of the reply exceed the reserved tokens."""

        def read_report() -> str:
            """Read a report."""
            return _text("r", 100)

        agent, model = self._make_agent(
            [],
            tools=[FunctionTool(read_report, is_read_only=True)],
        )
        n_calls = 12
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=f"call_{index}",
                            name="read_report",
                            input="{}",
                        ),
                    ],
                    is_last=True,
                )
                for index in range(n_calls)
            ]
            + [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )

        await agent.reply(UserMsg("User", "my question", id="request"))

        self.assertGreater(len(model.recorded_structured_messages), 0)
        self.assertListEqual(
            [
                [msg.get_text_content() for msg in messages].count(
                    "my question",
                )
                for messages in model.recorded_messages
            ],
            [1] * (n_calls + 1),
        )

    async def test_completed_request_is_not_replayed(self) -> None:
        """A completed request must not become the next instruction."""
        for action in ("peer", "continue", "manual"):
            with self.subTest(action=action):
                agent, model = self._make_agent([], system_tokens=120)
                model.set_responses(
                    [
                        ChatResponse(
                            content=[TextBlock(text=_text("a", 700))],
                            is_last=True,
                        ),
                        ChatResponse(
                            content=[TextBlock(text="ok")],
                            is_last=True,
                        ),
                    ],
                )
                await agent.reply(UserMsg("User", "Draft it", id="draft"))
                if action == "manual":
                    await agent.compress_context()
                    remaining = agent.state.context
                else:
                    peer = AssistantMsg("Bob", "Proofread it", id="peer")
                    await agent.reply(peer if action == "peer" else None)
                    remaining = model.recorded_messages[-1][2:]

                self.assertEqual(len(model.recorded_structured_messages), 1)
                self.assertEqual(self._ids(remaining), [])
                self.assertEqual(agent.state.reply_context.request_ids, [])

    async def test_direct_interrupt_ends_request_before_checkpoint(
        self,
    ) -> None:
        """Do not restore an interrupted input after reloading the state."""
        for stop in (ReplyStartEvent, ModelCallEndEvent):
            with self.subTest(stop=stop):
                history = []
                if stop is ReplyStartEvent:
                    history.append(AssistantMsg("Friday", _text("h", 700)))
                agent, model = self._make_agent(history, system_tokens=120)
                model.set_responses(
                    [
                        ChatResponse(
                            content=[TextBlock(text=_text("a", 700))],
                            is_last=True,
                        ),
                    ],
                )
                stream = agent.reply_stream(
                    UserMsg("User", "Draft it", id="draft"),
                )
                async for event in stream:
                    if isinstance(event, stop):
                        break
                else:
                    self.fail(f"Missing {stop.__name__}")
                await stream.aclose()
                self.assertEqual(
                    agent.state.reply_context.request_ids,
                    ["draft"],
                )

                events = list(Agent.interrupt_reply(agent.state, agent.name))
                self.assertEqual([type(e) for e in events], [ReplyEndEvent])
                self.assertEqual(agent.state.reply_context.request_ids, [])
                saved = agent.state.model_dump_json()
                agent.state = AgentState.model_validate_json(saved)
                await agent.compress_context()

                self.assertEqual(len(model.recorded_structured_messages), 1)
                self.assertEqual(agent.state.context, [])
                self.assertIsNone(agent.state.interrupted_input_id)

                if stop is ReplyStartEvent:
                    # A new user input can immediately follow the old one.
                    agent.state = AgentState.model_validate_json(saved)
                    await agent.reply(UserMsg("User", "Review it", id="new"))
                    self.assertEqual(
                        self._ids(model.recorded_messages[-1][2:]),
                        ["new"],
                    )

    async def test_restored_request_is_archived_once(self) -> None:
        """Archive each block once across compression and state reload."""

        def archived_blocks(path: Path) -> list[dict]:
            """Read the original request's archived blocks."""
            return [
                block
                for line in path.read_text("utf-8").splitlines()
                if (msg := json.loads(line))["id"] == "request"
                for block in msg["content"]
            ]

        for split in (False, True):
            with self.subTest(split), tempfile.TemporaryDirectory() as wd:
                request = UserMsg(
                    "User",
                    [
                        TextBlock(text=_text("q", 30)),
                        TextBlock(text=_text("d", 80)),
                    ],
                    id="request",
                )
                agent, _ = self._make_agent(
                    [AssistantMsg("Friday", _text("a", 700)), request],
                    system_tokens=10 if split else 120,
                )
                workspace = LocalWorkspace(workdir=wd)
                agent.offloader = workspace
                with patch.object(
                    workspace,
                    "get_instructions",
                    return_value="",
                ):
                    await agent.compress_context()
                    self.assertEqual(agent.state.context, [request])
                    path = Path(wd) / "sessions" / "123" / "context.jsonl"

                    blocks = request.model_dump(mode="json")["content"]
                    self.assertEqual(
                        archived_blocks(path),
                        blocks[:1] if split else blocks,
                    )
                    state = agent.state.model_dump_json()
                    agent.state = AgentState.model_validate_json(state)
                    await agent.observe(
                        [
                            AssistantMsg("Friday", _text("a", 800)),
                            UserMsg("User", "Proofread it", id="next"),
                        ],
                    )
                    # Force offload even with a short temporary directory.
                    await agent.compress_context(
                        context_config=ContextConfig(reserve_ratio=0.05),
                    )
                    self.assertEqual(self._ids(agent.state.context), ["next"])
                    self.assertEqual(archived_blocks(path), blocks)
                    self.assertEqual(
                        agent.state.offloaded_user_blocks,
                        [("next", agent.state.context[0].content[0].id)],
                    )

    async def test_finished_work_is_summarized_with_the_request(
        self,
    ) -> None:
        """In the middle of a reply, the tool results that aren't reserved
        are summarized together with the request they belong to."""
        agent, model = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 100), id="old_2"),
                UserMsg("User", "my question", id="request"),
                AssistantMsg("Friday", _tool_pairs(9, 80), id="answer"),
            ],
        )
        agent.state.reply_context.request_ids = ["request"]

        await agent.compress_context()

        summarized = model.recorded_structured_messages[0][1:-1]
        self.assertListEqual(
            self._ids(summarized),
            ["old_1", "old_2", "request", "answer"],
        )
        self.assertListEqual(
            [block.id for block in summarized[-1].content],
            [f"call_{index}" for index in range(8) for _ in range(2)],
        )
        # The request is placed before the latest tool result
        self.assertListEqual(
            self._ids(agent.state.context),
            ["request", "answer"],
        )
        self.assertListEqual(
            [block.id for block in agent.state.context[-1].content],
            ["call_8", "call_8"],
        )

    async def test_reserved_request_stays_in_place(self) -> None:
        """A request that the split already reserved keeps its position after
        the earlier reserved messages."""
        agent, _ = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _tool_pairs(10, 80), id="old_2"),
                UserMsg("User", "my question", id="request"),
            ],
        )

        await agent.compress_context()

        self.assertListEqual(
            self._ids(agent.state.context),
            ["old_2", "request"],
        )
        self.assertListEqual(
            [block.id for block in agent.state.context[0].content],
            ["call_9", "call_9"],
        )

    async def test_consecutive_user_messages_are_kept_together(self) -> None:
        """A request sent as several messages is kept completely."""
        agent, model = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 600), id="old_2"),
                UserMsg("User", "summarize this document", id="request_1"),
                UserMsg("User", _text("d", 200), id="request_2"),
            ],
        )

        await agent.compress_context()

        self.assertListEqual(
            self._ids(model.recorded_structured_messages[0][1:-1]),
            ["old_1", "old_2", "request_1", "request_2"],
        )
        self.assertListEqual(
            self._ids(agent.state.context),
            ["request_1", "request_2"],
        )

    async def test_split_request_is_restored_without_duplicates(
        self,
    ) -> None:
        """A request whose last block alone fits into the reserved tokens is
        kept completely and only once."""
        agent, model = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 700), id="old_2"),
                UserMsg(
                    "User",
                    [
                        TextBlock(text=_text("q", 30)),
                        TextBlock(text=_text("d", 80)),
                    ],
                    id="request",
                ),
            ],
        )

        await agent.compress_context()

        summarized = model.recorded_structured_messages[0][1:-1]
        self.assertListEqual(
            self._ids(summarized),
            ["old_1", "old_2", "request"],
        )
        self.assertListEqual(
            [block.text for block in summarized[-1].content],
            [_text("q", 30)],
        )
        self.assertListEqual(self._ids(agent.state.context), ["request"])
        self.assertListEqual(
            [block.text for block in agent.state.context[0].content],
            [_text("q", 30), _text("d", 80)],
        )

    async def test_request_is_kept_below_the_limit(self) -> None:
        """A request is kept only if the compressed context, including the
        new summary and the tool schemas, is below the ratio where the next
        compression isn't due right away."""

        def read_report() -> str:
            """Read a report."""
            return "report"

        tool = FunctionTool(read_report, description=_text("t", 100))
        # The compressed context is 10 + 500 tokens plus the summary
        cases: list[tuple[str, int, list, list[str]]] = [
            ("short summary", 1, [], ["request"]),
            ("long summary", 20, [], []),
            ("tool schemas", 1, [tool], []),
        ]
        for name, n_tokens_per_field, tools, expected_ids in cases:
            with self.subTest(name):
                agent, model = self._make_agent(
                    [
                        UserMsg("User", "hi", id="old_1"),
                        AssistantMsg("Friday", _text("a", 300), id="old_2"),
                        UserMsg("User", _text("q", 500), id="request"),
                    ],
                    tools=tools,
                )
                self._set_summary(model, n_tokens_per_field)

                await agent.compress_context()

                self.assertListEqual(
                    self._ids(agent.state.context),
                    expected_ids,
                )

    async def test_long_summary_does_not_compress_every_step(self) -> None:
        """A request that doesn't fit next to a long summary doesn't make
        every later step compress again."""

        def read_report() -> str:
            """Read a report."""
            return "ok"

        agent, model = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 300), id="old_2"),
            ],
            tools=[FunctionTool(read_report, is_read_only=True)],
        )
        self._set_summary(model, 60)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=f"call_{index}",
                            name="read_report",
                            input="{}",
                        ),
                    ],
                    is_last=True,
                )
                for index in range(4)
            ]
            + [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )

        await agent.reply(UserMsg("User", _text("q", 500), id="request"))

        self.assertEqual(len(model.recorded_messages), 5)
        self.assertEqual(len(model.recorded_structured_messages), 1)

    async def test_request_is_kept_below_the_given_trigger_ratio(
        self,
    ) -> None:
        """A request isn't kept if the compressed context would still reach
        the trigger ratio of the given config, which would make it larger
        than before the compression."""
        agent, model = self._make_agent(
            [UserMsg("User", _text("q", 300), id="request")],
        )

        await agent.compress_context(
            context_config=ContextConfig(
                trigger_ratio=0.3,
                context_buffer_ratio=0.1,
            ),
        )

        self.assertListEqual(
            self._ids(model.recorded_structured_messages[0][1:-1]),
            ["request"],
        )
        self.assertListEqual(agent.state.context, [])

    async def test_compression_tool_keeps_the_request(self) -> None:
        """The limit for the request isn't lowered together with the trigger
        ratio of the compression tool."""
        agent, _ = self._make_agent(
            [
                UserMsg("User", "hi", id="old_1"),
                AssistantMsg("Friday", _text("a", 200), id="old_2"),
                UserMsg("User", _text("q", 500), id="request"),
            ],
        )

        await agent._compress_context_tool()

        self.assertListEqual(self._ids(agent.state.context), ["request"])

    async def test_compression_tool_reports_success_in_first_reply(
        self,
    ) -> None:
        """The tool reports the compression although the number of messages
        is the same before and after it."""
        agent, model = self._make_agent(
            [
                UserMsg("User", "my question", id="request"),
                AssistantMsg("Friday", _tool_pairs(8, 80), id="answer"),
            ],
        )
        agent.state.reply_context.request_ids = ["request"]

        chunk = await agent._compress_context_tool()

        self.assertEqual(len(model.recorded_structured_messages), 1)
        self.assertListEqual(
            self._ids(agent.state.context),
            ["request", "answer"],
        )
        self.assertEqual(
            chunk.content[0].text,
            "Context compressed successfully.",
        )
