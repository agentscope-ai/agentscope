# -*- coding: utf-8 -*-
# pylint: disable=protected-access,unused-argument
"""Toolkit test case."""
import asyncio
import base64
import json
import operator
import pickle
import threading
from collections import Counter
from enum import Enum
from functools import partial
from textwrap import dedent
from typing import (
    Annotated,
    Any,
    AsyncGenerator,
    Awaitable,
    Generator,
    Literal,
)
from unittest import TestCase
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from uuid import UUID

import anyio
import mcp.types
from mcp.shared.exceptions import MCPError
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
)
from pydantic.json_schema import PydanticJsonSchemaWarning
from pydantic_core import PydanticCustomError
from utils import (
    AnyString,
    MockModel,
    expected_tool_chunk,
    expected_tool_results,
    tool_results,
)

from agentscope.agent import Agent
from agentscope.event import ToolResultStartEvent
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.state import AgentState
from agentscope.message import (
    AssistantMsg,
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    DataBlock,
    Base64Source,
    URLSource,
)
from agentscope.tool import (
    MCPTool,
    Toolkit,
    ToolBase,
    ToolChunk,
    ToolResponse,
    ToolGroup,
    FunctionTool,
    TaskList,
    ToolMiddlewareBase,
)
from agentscope.permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
)
from agentscope.exception import (
    ContentBlockedError,
    ModelGenerationError,
    ToolNotFoundError,
    ToolGroupInactiveError,
)


class Tool1(ToolBase):
    """A simple tool for testing."""

    name: str = "tool_1"
    description: str = "A simple tool for testing."
    input_schema: dict = {
        "type": "object",
        "properties": {},
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Do you want to use my_tool?",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        """Run the tool."""
        return ToolChunk(
            content=[TextBlock(text="Hello, world!")],
        )


class Tool2(ToolBase):
    """Test tool 2"""

    name: str = "tool_2"
    description: str = "Test tool 2."
    input_schema: dict = {
        "type": "object",
        "properties": {},
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Do you want to use my_tool?",
        )

    async def call(self, **kwargs: Any) -> AsyncGenerator[ToolChunk, None]:
        """Run the tool."""
        yield ToolChunk(
            content=[TextBlock(text="123", id="a")],
        )
        yield ToolChunk(
            content=[TextBlock(text="456", id="b")],
        )
        yield ToolChunk(
            content=[TextBlock(text="789", id="b")],
        )
        yield ToolChunk(
            content=[
                DataBlock(
                    id="1",
                    source=Base64Source(
                        data="abc",
                        media_type="image/jpeg",
                    ),
                ),
            ],
        )
        yield ToolChunk(
            content=[
                DataBlock(
                    id="2",
                    source=Base64Source(
                        data="***",
                        media_type="image/jpeg",
                    ),
                ),
            ],
        )
        yield ToolChunk(
            content=[
                DataBlock(
                    id="1",
                    source=Base64Source(
                        data="def",
                        media_type="image/jpeg",
                    ),
                ),
            ],
        )


class NamedMCPTool(ToolBase):
    """A mock MCP tool with a configurable name."""

    description: str = "A tool listed by an MCP server."
    input_schema: dict = {
        "type": "object",
        "properties": {},
    }
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = True

    def __init__(self, name: str) -> None:
        """Initialize the tool with the given name.

        Args:
            name (`str`):
                The tool name presented to the agent.
        """
        self.name = name

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="The MCP tool is allowed.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        """Run the tool."""
        return ToolChunk(content=[TextBlock(text=self.name)])


def _tool_names(schemas: list[dict]) -> list[str]:
    """Extract tool names in schema order."""
    return [schema["function"]["name"] for schema in schemas]


def _aliased_slot(
    n: Annotated[int, Field(alias="number")] = 5,
    /,
    **kwargs: Any,
) -> list:
    """Expose an optional positional slot and collect extra keywords."""
    return [n, kwargs]


def _uuid_hex(_agent_state: UUID) -> str:
    """Read a UUID supplied as an ordinary tool argument."""
    return _agent_state.hex


class ToolkitTest(IsolatedAsyncioTestCase):
    """The toolkit test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""

    async def test_initialize(self) -> None:
        """The template test."""

        # Initialize the toolkit
        toolkit = Toolkit()

        # No tools
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 0)

        # Initialize the toolkit with tools
        toolkit = Toolkit(tools=[Tool1(), Tool2()])
        schemas = await toolkit.get_tool_schemas()
        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "tool_1",
                        "description": "A simple tool for testing.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "tool_2",
                        "description": "Test tool 2.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                        },
                    },
                },
            ],
        )

    async def test_clear_keeps_the_basic_group(self) -> None:
        """Clearing resets the toolkit to its initial state, so the reserved
        "basic" group is still there and accepts tools afterwards."""
        toolkit = Toolkit(
            tools=[Tool1()],
            tool_groups=[
                ToolGroup(
                    name="extra",
                    description="A group for testing.",
                    tools=[Tool2()],
                ),
            ],
        )
        self.assertListEqual(
            [_.name for _ in toolkit.tool_groups],
            ["basic", "extra"],
        )

        toolkit.clear()

        self.assertListEqual(
            [_.name for _ in toolkit.tool_groups],
            ["basic"],
        )
        self.assertListEqual(toolkit.tool_groups[0].tools, [])

        # Adding a tool still works, and the meta tool sees the reset groups
        await toolkit.add_tool(Tool1())
        self.assertListEqual(
            [_.name for _ in toolkit.tool_groups[0].tools],
            ["tool_1"],
        )
        self.assertNotIn(
            "extra",
            toolkit.builtin_meta_tool.tool.input_schema["properties"],
        )

    async def test_tool_state_injection_is_opt_in(self) -> None:
        """Only tools that opt in receive the current agent state."""
        received = []

        class RecordingTool(Tool1):
            """Record the exact arguments passed by the toolkit."""

            async def __call__(self, **kwargs: Any) -> ToolChunk:
                """Capture the invocation before returning a result."""
                received.append(kwargs)
                return ToolChunk(content=[])

        state = AgentState()
        call = ToolCallBlock(id="call_1", name="tool_1", input="{}")
        for inject in (False, True):
            tool = RecordingTool()
            tool.is_state_injected = inject
            toolkit = Toolkit(tools=[tool])
            async for _ in toolkit.call_tool(call, state):
                pass

        self.assertEqual(received, [{}, {"_agent_state": state}])

    async def test_tool(self) -> None:
        """Test executing a tool."""
        toolkit = Toolkit(tools=[Tool1(), Tool2()])
        state = AgentState()

        # Test Tool1 (returns single ToolChunk)
        tool_call_1 = ToolCallBlock(
            id="test_1",
            name="tool_1",
            input=json.dumps({}),
        )

        chunks_1 = []
        response_1 = None
        async for result in toolkit.call_tool(tool_call_1, state):
            if isinstance(result, ToolChunk):
                chunks_1.append(result)
            elif isinstance(result, ToolResponse):
                response_1 = result

        # Verify Tool1 chunks
        self.assertEqual(len(chunks_1), 1)
        self.assertDictEqual(
            chunks_1[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Hello, world!",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Verify Tool1 response
        self.assertIsNotNone(response_1)
        self.assertDictEqual(
            response_1.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Hello, world!",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_1",
            },
        )

        # Test Tool2 (returns async generator of ToolChunks)
        tool_call_2 = ToolCallBlock(
            id="test_2",
            name="tool_2",
            input=json.dumps({}),
        )

        chunks_2 = []
        response_2 = None
        async for result in toolkit.call_tool(tool_call_2, state):
            if isinstance(result, ToolChunk):
                chunks_2.append(result)
            elif isinstance(result, ToolResponse):
                response_2 = result

        # Verify Tool2 chunks
        self.assertEqual(len(chunks_2), 6)

        # First chunk - TextBlock id="a"
        self.assertDictEqual(
            chunks_2[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "a",
                        "text": "123",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Second chunk - TextBlock id="b"
        self.assertDictEqual(
            chunks_2[1].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "b",
                        "text": "456",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Third chunk - TextBlock id="b" (same id as second)
        self.assertDictEqual(
            chunks_2[2].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "b",
                        "text": "789",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Fourth chunk - DataBlock id="1"
        self.assertDictEqual(
            chunks_2[3].model_dump(),
            {
                "content": [
                    {
                        "type": "data",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "1",
                        "name": None,
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "abc",
                        },
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Fifth chunk - DataBlock id="2"
        self.assertDictEqual(
            chunks_2[4].model_dump(),
            {
                "content": [
                    {
                        "type": "data",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "2",
                        "name": None,
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "***",
                        },
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Sixth chunk - DataBlock id="1" (same id as fourth)
        self.assertDictEqual(
            chunks_2[5].model_dump(),
            {
                "content": [
                    {
                        "type": "data",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "1",
                        "name": None,
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "def",
                        },
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Verify Tool2 response - blocks with same id are merged,
        # and consecutive TextBlocks are also merged
        # TextBlock id="a" (123) + id="b" (456) + id="b" (789) -> merged to
        # "123456789" with id="a"
        # DataBlock id="1" appears twice, should be merged to "abcdef"
        self.assertIsNotNone(response_2)
        self.assertDictEqual(
            response_2.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "a",
                        # All consecutive TextBlocks merged
                        "text": "123456789",
                    },
                    {
                        "type": "data",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "1",
                        "name": None,
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "abcdef",  # Merged: "abc" + "def"
                        },
                    },
                    {
                        "type": "data",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": "2",
                        "name": None,
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": "***",
                        },
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_2",
            },
        )

    async def test_fatal_tool_errors_propagate(self) -> None:
        """Expose the original failure without a synthetic final result."""
        cause = RuntimeError("upstream")
        progress = ToolChunk(content=[TextBlock(text="partial")])

        async def fail() -> None:
            """Fail before returning a result."""
            raise error from cause

        async def stream() -> AsyncGenerator[ToolChunk, None]:
            """Fail after emitting progress."""
            yield progress
            await fail()

        toolkit = Toolkit(tools=[FunctionTool(fail), FunctionTool(stream)])
        for name, expected in (("fail", []), ("stream", [progress])):
            for error in (
                ModelGenerationError(
                    "paused",
                    provider="anthropic",
                    reason="pause_turn",
                    fallback_allowed=False,
                ),
                ModelGenerationError(
                    "partial",
                    provider="mock",
                    reason="server_error",
                    retryable=True,
                    partial_output=True,
                ),
                ModelGenerationError(
                    "no retry",
                    provider="mock",
                    reason="cancelled",
                ),
                ModelGenerationError(
                    "no fallback",
                    provider="mock",
                    reason="limited",
                    retryable=True,
                    fallback_allowed=False,
                ),
                ContentBlockedError("blocked", requires_review=True),
            ):
                with self.subTest(tool=name, error=str(error)):
                    call = ToolCallBlock(id="1", name=name, input="{}")
                    seen = []
                    results = toolkit.call_tool(call, AgentState())
                    with self.assertRaises(type(error)) as caught:
                        async for item in results:
                            seen.append(item)
                    self.assertIs(caught.exception, error)
                    self.assertIs(caught.exception.__cause__, cause)
                    self.assertEqual(seen, expected)

    async def test_handled_tool_failures_keep_final_result(self) -> None:
        """Handled failures still produce a chunk and one final response."""

        async def fail() -> None:
            """Raise a handled error."""
            raise error

        toolkit = Toolkit(tools=[FunctionTool(fail)])
        for error, state in (
            (RuntimeError("boom"), ToolResultState.ERROR),
            (
                ModelGenerationError(
                    "bad",
                    provider="openai",
                    reason="server_error",
                    retryable=True,
                ),
                ToolResultState.ERROR,
            ),
            (MCPError(-32602, "invalid"), ToolResultState.ERROR),
            (asyncio.CancelledError(), ToolResultState.INTERRUPTED),
        ):
            with self.subTest(error=type(error).__name__):
                call = ToolCallBlock(id="1", name="fail", input="{}")
                results = toolkit.call_tool(call, AgentState())
                chunk, result = [item async for item in results]
                self.assertIsInstance(chunk, ToolChunk)
                self.assertEqual(chunk.state, state)
                self.assertEqual(
                    result,
                    ToolResponse(id="1", content=chunk.content, state=state),
                )

    async def test_tool_error_text(self) -> None:
        """Test error text for bare, ordinary, and grouped exceptions."""

        def raise_bare_timeout() -> None:
            """Raise an exception without a message."""
            raise TimeoutError()

        def raise_with_message() -> None:
            """Raise an exception with a message."""
            raise ValueError("boom")

        def raise_group() -> None:
            """Raise an exception group with a leaf cause."""
            raise ExceptionGroup("unhandled errors", [KeyError("missing")])

        for func, expected_text in (
            (raise_bare_timeout, "TimeoutError"),
            (raise_with_message, "boom"),
            (raise_group, "'missing'"),
        ):
            with self.subTest(tool=func.__name__):
                toolkit = Toolkit(tools=[FunctionTool(func)])
                responses = [
                    chunk.model_dump()
                    async for chunk in toolkit.call_tool(
                        ToolCallBlock(id="1", name=func.__name__, input="{}"),
                        AgentState(),
                    )
                    if isinstance(chunk, ToolResponse)
                ]
                self.assertEqual(
                    responses,
                    [
                        {
                            "content": [
                                {
                                    "type": "text",
                                    "created_at": AnyString(),
                                    "finished_at": None,
                                    "id": AnyString(),
                                    "text": expected_text,
                                },
                            ],
                            "state": "error",
                            "metadata": {},
                            "id": "1",
                        },
                    ],
                )

    async def test_tool_response_merges_base64_chunks_by_bytes(self) -> None:
        """Base64 chunks with padding should merge as bytes, not strings."""
        response = ToolResponse(id="tool")
        first = base64.b64encode(b"hello").decode("ascii")
        second = base64.b64encode(b"world").decode("ascii")

        response.append_chunk(
            ToolChunk(
                content=[
                    DataBlock(
                        id="image",
                        source=Base64Source(
                            data=first,
                            media_type="image/png",
                        ),
                    ),
                ],
            ),
        )
        response.append_chunk(
            ToolChunk(
                content=[
                    DataBlock(
                        id="image",
                        source=Base64Source(
                            data=second,
                            media_type="image/png",
                        ),
                    ),
                ],
            ),
        )

        self.assertEqual(
            response.model_dump(),
            {
                "id": "tool",
                "state": "success",
                "metadata": {},
                "content": [
                    {
                        "type": "data",
                        "id": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(b"helloworld").decode(),
                        },
                        "name": None,
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
            },
        )

    async def test_tool_response_groups_streamed_blocks(self) -> None:
        """The response and event replay preserve interleaved tool output."""

        class CustomDataBlock(DataBlock):
            """A tool-provided data block subclass."""

        text = TextBlock(id="s", text="progress")
        before = TextBlock(id="s", text="before")
        after = TextBlock(id="s", text="after")
        first = CustomDataBlock(
            id="s",
            source=Base64Source(data="YQ==", media_type="audio/wav"),
        )
        second = DataBlock(
            id="s",
            source=Base64Source(data="Yg==", media_type="audio/wav"),
        )
        urls = [
            DataBlock(
                id="s",
                source=URLSource(url=url, media_type="image/png"),
            )
            for url in ("https://example.org/one", "https://example.org/two")
        ]
        blocks = [text, urls[0], first, before, urls[1], second, after]
        expected: dict[str, Any] = {
            "id": "tool",
            "state": "success",
            "metadata": {},
            "content": [
                text.model_dump(),
                urls[0].model_dump(),
                {
                    **first.model_dump(),
                    "source": {
                        "type": "base64",
                        "data": "YWI=",
                        "media_type": "audio/wav",
                    },
                },
                before.model_dump(),
                urls[1].model_dump(),
                after.model_dump(),
            ],
        }

        agent = Agent(name="agent", system_prompt="", model=MockModel())
        for chunks in ([blocks], [[block] for block in blocks]):
            with self.subTest(chunk_count=len(chunks)):
                response = ToolResponse(id="tool")
                message = AssistantMsg(
                    name=agent.name,
                    id=agent.state.reply_id,
                    content=[],
                )
                message.append_event(
                    ToolResultStartEvent(
                        reply_id=message.id,
                        tool_call_id=response.id,
                        tool_call_name="stream",
                    ),
                )
                for content in chunks:
                    response.append_chunk(ToolChunk(content=content))
                    # pylint: disable-next=protected-access
                    async for event in agent._convert_tool_chunk_to_event(
                        response.id,
                        content,
                    ):
                        message.append_event(event)
                self.assertEqual(response.model_dump(), expected)
                self.assertEqual(
                    message.content[0].model_dump()["output"],
                    [
                        {
                            **block,
                            "created_at": AnyString(),
                            "id": AnyString()
                            if block["type"] == "text"
                            else block["id"],
                        }
                        for block in expected["content"]
                    ],
                )


class RegisterFunctionTest(IsolatedAsyncioTestCase):
    """Test registering different functions in the toolkit."""

    def test_callable_object_default_name(self) -> None:
        """Infer callable names while preserving explicit names."""

        class Echo:
            """Echo a value asynchronously."""

            async def __call__(self, value: str) -> str:
                return value

        renamed = partial(Echo())
        renamed.__name__ = "renamed_echo"
        for func, name, expected in (
            (Echo(), None, "Echo"),
            (partial(Echo()), None, "Echo"),
            (renamed, None, "renamed_echo"),
            (Echo(), "custom_echo", "custom_echo"),
        ):
            with self.subTest(expected=expected):
                tool = FunctionTool(func, name=name)
                self.assertEqual(tool.name, expected)

    async def test_sync_function_returning_awaitable(self) -> None:
        """Await the coroutine returned by a sync function."""

        async def finish(value: str) -> ToolChunk:
            """Create the deferred tool result."""
            return ToolChunk(content=[TextBlock(text=value)])

        def deferred(value: str) -> Awaitable[ToolChunk]:
            """Return a coroutine without executing it."""
            return finish(value)

        toolkit = Toolkit(tools=[FunctionTool(deferred)])
        results = [
            item
            async for item in toolkit.call_tool(
                ToolCallBlock(
                    id="awaitable",
                    name="deferred",
                    input='{"value": "completed"}',
                ),
                AgentState(),
            )
        ]
        self.assertDictEqual(
            results[-1].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "completed",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "awaitable",
            },
        )

    async def test_async_callable_tool(self) -> None:
        """Await an async callable object."""

        class Deferred:
            """A callable tool that resolves asynchronously."""

            async def __call__(self, value: str) -> ToolChunk:
                """Create a tool result asynchronously.

                Args:
                    value (`str`):
                        The text to include in the result.

                Returns:
                    `ToolChunk`:
                        The completed tool result.
                """
                return ToolChunk(content=[TextBlock(text=value)])

        tool = FunctionTool(Deferred(), name="deferred")
        result = await tool.call(value="completed")
        self.assertDictEqual(
            result.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "completed",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_sync_non_streaming_function(self) -> None:
        """Test registering a synchronous non-streaming function."""

        def add_numbers(a: int, b: int) -> ToolChunk:
            """Add two numbers together.

            Args:
                a: The first number
                b: The second number
            """
            result = a + b
            return ToolChunk(
                content=[TextBlock(text=f"Result: {result}")],
            )

        toolkit = Toolkit(
            tools=[FunctionTool(add_numbers)],
        )

        # Test schema
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 1)
        self.assertDictEqual(
            schemas[0],
            {
                "type": "function",
                "function": {
                    "name": "add_numbers",
                    "description": "Add two numbers together.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {
                                "type": "integer",
                                "description": "The first number",
                            },
                            "b": {
                                "type": "integer",
                                "description": "The second number",
                            },
                        },
                        "required": ["a", "b"],
                    },
                },
            },
        )

        # Test execution
        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_add",
            name="add_numbers",
            input=json.dumps({"a": 3, "b": 5}),
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        # Verify chunks
        self.assertEqual(len(chunks), 1)
        self.assertDictEqual(
            chunks[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Result: 8",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Verify response
        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Result: 8",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_add",
            },
        )

    async def test_sync_function_returning_plain_string(self) -> None:
        """Test wrapping a sync function that returns a plain string."""

        def get_weather(location: str) -> str:
            """Get weather information.

            Args:
                location: The location to get weather for
            """
            return f"The weather in {location} is sunny."

        toolkit = Toolkit(
            tools=[FunctionTool(get_weather)],
        )

        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_weather",
            name="get_weather",
            input=json.dumps({"location": "Chengdu"}),
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(len(chunks), 1)
        self.assertDictEqual(
            chunks[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "The weather in Chengdu is sunny.",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "The weather in Chengdu is sunny.",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_weather",
            },
        )

    async def test_async_function_returning_json_serializable_value(
        self,
    ) -> None:
        """Test wrapping an async function that returns a JSON value."""

        async def get_weather(location: str) -> dict:
            """Get weather information.

            Args:
                location: The location to get weather for
            """
            return {
                "location": location,
                "weather": {
                    "condition": "sunny",
                    "temperature": 22,
                },
            }

        toolkit = Toolkit(
            tools=[FunctionTool(get_weather)],
        )

        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_weather_json",
            name="get_weather",
            input=json.dumps({"location": "成都"}),
        )
        expected_text = json.dumps(
            {
                "location": "成都",
                "weather": {
                    "condition": "sunny",
                    "temperature": 22,
                },
            },
            ensure_ascii=False,
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content[0].text, expected_text)

        self.assertIsNotNone(response)
        self.assertEqual(response.content[0].text, expected_text)

    async def test_sync_streaming_function(self) -> None:
        """Test registering a synchronous streaming function."""

        def count_to_n(n: int) -> Generator[ToolChunk, None, None]:
            """Count from 1 to n.

            Args:
                n: The number to count to
            """
            for i in range(1, n + 1):
                yield ToolChunk(
                    content=[TextBlock(text=str(i))],
                )

        toolkit = Toolkit(
            tools=[
                FunctionTool(
                    func=count_to_n,
                ),
            ],
        )

        # Test schema
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 1)
        self.assertDictEqual(
            schemas[0],
            {
                "type": "function",
                "function": {
                    "name": "count_to_n",
                    "description": "Count from 1 to n.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "n": {
                                "type": "integer",
                                "description": "The number to count to",
                            },
                        },
                        "required": ["n"],
                    },
                },
            },
        )

        # Test execution
        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_count",
            name="count_to_n",
            input=json.dumps({"n": 3}),
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        # Verify chunks
        self.assertEqual(len(chunks), 3)
        for i, chunk in enumerate(chunks, 1):
            self.assertDictEqual(
                chunk.model_dump(),
                {
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": str(i),
                        },
                    ],
                    "state": "running",
                    "is_last": True,
                    "metadata": {},
                    "id": AnyString(),
                },
            )

        # Verify response - consecutive TextBlocks are merged
        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "123",  # All consecutive TextBlocks merged
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_count",
            },
        )

    async def test_sync_streaming_function_returning_plain_values(
        self,
    ) -> None:
        """Test wrapping a sync generator that yields plain values."""

        def stream_weather() -> Generator[Any, None, None]:
            """Stream weather information."""
            yield "checking"
            yield {
                "condition": "sunny",
                "temperature": 22,
            }

        toolkit = Toolkit(
            tools=[FunctionTool(stream_weather)],
        )

        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_weather_stream",
            name="stream_weather",
            input=json.dumps({}),
        )
        expected_dict_text = json.dumps(
            {
                "condition": "sunny",
                "temperature": 22,
            },
            ensure_ascii=False,
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(
            [chunk.content[0].text for chunk in chunks],
            ["checking", expected_dict_text],
        )

        self.assertIsNotNone(response)
        self.assertEqual(
            response.content[0].text,
            f"checking{expected_dict_text}",
        )

    async def test_async_non_streaming_function(self) -> None:
        """Test registering an asynchronous non-streaming function."""

        async def multiply_numbers(x: float, y: float) -> ToolChunk:
            """Multiply two numbers.

            Args:
                x: The first number
                y: The second number
            """
            result = x * y
            return ToolChunk(
                content=[TextBlock(text=f"Product: {result}")],
            )

        toolkit = Toolkit(
            tools=[FunctionTool(multiply_numbers)],
        )

        # Test schema
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 1)
        self.assertDictEqual(
            schemas[0],
            {
                "type": "function",
                "function": {
                    "name": "multiply_numbers",
                    "description": "Multiply two numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "x": {
                                "type": "number",
                                "description": "The first number",
                            },
                            "y": {
                                "type": "number",
                                "description": "The second number",
                            },
                        },
                        "required": ["x", "y"],
                    },
                },
            },
        )

        # Test execution
        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_multiply",
            name="multiply_numbers",
            input=json.dumps({"x": 2.5, "y": 4.0}),
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        # Verify chunks
        self.assertEqual(len(chunks), 1)
        self.assertDictEqual(
            chunks[0].model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Product: 10.0",
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

        # Verify response
        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "Product: 10.0",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_multiply",
            },
        )

    async def test_async_streaming_function(self) -> None:
        """Test registering an asynchronous streaming function."""

        async def generate_sequence(
            start: int,
            end: int,
        ) -> AsyncGenerator[ToolChunk, None]:
            """Generate a sequence of numbers.

            Args:
                start: The starting number
                end: The ending number
            """
            for i in range(start, end + 1):
                yield ToolChunk(
                    content=[TextBlock(text=f"Number: {i}")],
                )

        toolkit = Toolkit(
            tools=[FunctionTool(generate_sequence)],
        )

        # Test schema
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 1)
        self.assertDictEqual(
            schemas[0],
            {
                "type": "function",
                "function": {
                    "name": "generate_sequence",
                    "description": "Generate a sequence of numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "start": {
                                "type": "integer",
                                "description": "The starting number",
                            },
                            "end": {
                                "type": "integer",
                                "description": "The ending number",
                            },
                        },
                        "required": ["start", "end"],
                    },
                },
            },
        )

        # Test execution
        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_sequence",
            name="generate_sequence",
            input=json.dumps({"start": 5, "end": 7}),
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        # Verify chunks
        self.assertEqual(len(chunks), 3)
        for chunk, num in zip(chunks, [5, 6, 7]):
            self.assertDictEqual(
                chunk.model_dump(),
                {
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": f"Number: {num}",
                        },
                    ],
                    "state": "running",
                    "is_last": True,
                    "metadata": {},
                    "id": AnyString(),
                },
            )

        # Verify response - consecutive TextBlocks are merged
        self.assertIsNotNone(response)
        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        # All consecutive TextBlocks merged
                        "text": "Number: 5Number: 6Number: 7",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_sequence",
            },
        )

    async def test_async_streaming_function_returning_plain_values(
        self,
    ) -> None:
        """Test wrapping an async generator that yields plain values."""

        async def stream_status() -> AsyncGenerator[Any, None]:
            """Stream status information."""
            yield "started"
            yield {
                "done": True,
            }

        toolkit = Toolkit(
            tools=[FunctionTool(stream_status)],
        )

        state = AgentState()
        tool_call = ToolCallBlock(
            id="test_status_stream",
            name="stream_status",
            input=json.dumps({}),
        )
        expected_dict_text = json.dumps(
            {
                "done": True,
            },
            ensure_ascii=False,
        )

        chunks = []
        response = None
        async for result in toolkit.call_tool(tool_call, state):
            if isinstance(result, ToolChunk):
                chunks.append(result)
            elif isinstance(result, ToolResponse):
                response = result

        self.assertEqual(
            [chunk.content[0].text for chunk in chunks],
            ["started", expected_dict_text],
        )

        self.assertIsNotNone(response)
        self.assertEqual(
            response.content[0].text,
            f"started{expected_dict_text}",
        )

    async def test_state_injected_function(self) -> None:
        """Infer business parameters and inject state at invocation."""

        def echo(value: str, _agent_state: AgentState) -> str:
            """Return a value with the current session.

            Args:
                value: The value to return.
                _agent_state: The agent state injected by the toolkit.
            """
            return f"{value}:{_agent_state.session_id}"

        tool = FunctionTool(echo, is_state_injected=True)
        self.assertDictEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "string",
                        "description": "The value to return.",
                    },
                },
                "required": ["value"],
            },
        )

        state = AgentState(session_id="test-session")
        toolkit = Toolkit(tools=[tool])
        response = None
        async for result in toolkit.call_tool(
            ToolCallBlock(
                id="test_state_injection",
                name="echo",
                input=json.dumps({"value": "hello"}),
            ),
            state,
        ):
            if isinstance(result, ToolResponse):
                response = result

        self.assertDictEqual(
            response.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "hello:test-session",
                    },
                ],
                "state": "success",
                "metadata": {},
                "id": "test_state_injection",
            },
        )

    async def test_call_after_restoring_legacy_state(self) -> None:
        """Named inputs retain their meaning for all three signatures."""
        for func, kwargs, expected in (
            (dedent, {"text": "    body"}, "body"),
            (operator.mul, {"a": 6, "b": 7}, "42"),
            (Counter, {"iterable": 2}, '{"iterable": 2}'),
        ):
            with self.subTest(func=func):
                tool = FunctionTool(func, input_schema={"type": "object"})
                state = vars(tool).copy()
                del state["_positional_only_params"]
                del state["_accepts_extra_keywords"]
                with patch.object(
                    FunctionTool,
                    "__getstate__",
                    return_value=state,
                ):
                    restored = pickle.loads(pickle.dumps(tool))
                result = await restored.call(**kwargs)
                self.assertEqual(
                    (result.state, [block.text for block in result.content]),
                    (ToolResultState.RUNNING, [expected]),
                )

    async def test_restore_inferred_argument_validators(self) -> None:
        """A restored tool still converts ordinary state-named parameters."""
        key = UUID(int=1)
        restored = pickle.loads(pickle.dumps(FunctionTool(_uuid_hex)))
        self.assertEqual(
            await tool_results(restored, _agent_state=str(key)),
            expected_tool_results("1", key.hex),
        )

    async def test_call_after_restoring_cyclic_partial(self) -> None:
        """A partial's bound arguments are restored after its tool."""
        func = partial(operator.add, "prefix:")
        func.tool = FunctionTool(func, name="prefix")
        state = vars(func.tool)
        del state["_positional_only_params"]
        del state["_accepts_extra_keywords"]

        restored = pickle.loads(pickle.dumps(func))
        result = await restored.tool.call(b="body")
        self.assertEqual(
            [block.text for block in result.content],
            ["prefix:body"],
        )

    async def test_positional_only_parameters(self) -> None:
        """Positional-only parameters are exposed by name in the schema, so
        their named arguments must be passed by position."""

        def describe(
            a: int,
            b: int = 2,
            c: int = 3,
            /,
            d: int = 4,
            *,
            e: int = 5,
        ) -> str:
            """Describe the arguments.

            Args:
                a: The first value.
                b: The second value.
                c: The third value.
                d: The fourth value.
                e: The fifth value.
            """
            return f"{a} {b} {c} {d} {e}"

        toolkit = Toolkit(
            tools=[
                FunctionTool(describe),
                # A builtin whose parameters are all positional-only
                FunctionTool(operator.mul, name="mul"),
                FunctionTool(
                    Counter,
                    name="count",
                    input_schema={
                        "type": "object",
                        "properties": {},
                        "additionalProperties": {"type": "integer"},
                    },
                ),
            ],
        )
        self.assertEqual(
            toolkit.tool_groups[0].tools[0].input_schema,
            {
                "type": "object",
                "required": ["a"],
                "properties": {
                    "a": {
                        "type": "integer",
                        "description": "The first value.",
                    },
                    "b": {
                        "type": "integer",
                        "description": "The second value.",
                        "default": 2,
                    },
                    "c": {
                        "type": "integer",
                        "description": "The third value.",
                        "default": 3,
                    },
                    "d": {
                        "type": "integer",
                        "description": "The fourth value.",
                        "default": 4,
                    },
                    "e": {
                        "type": "integer",
                        "description": "The fifth value.",
                        "default": 5,
                    },
                },
            },
        )

        for name, arguments, expected in [
            (
                "describe",
                {"a": 1, "b": 6, "c": 7, "d": 8, "e": 9},
                "1 6 7 8 9",
            ),
            ("describe", {"a": 1}, "1 2 3 4 5"),
            # The omitted ``b`` still takes its default before ``c``
            ("describe", {"a": 1, "c": 7, "e": 9}, "1 2 7 4 9"),
            ("mul", {"a": 6, "b": 7}, "42"),
            # "iterable" is a counter key accepted through **kwds.
            (
                "count",
                {"iterable": 2, "apple": 1},
                json.dumps({"iterable": 2, "apple": 1}),
            ),
        ]:
            response = None
            async for result in toolkit.call_tool(
                ToolCallBlock(
                    id="test_positional_only",
                    name=name,
                    input=json.dumps(arguments),
                ),
                AgentState(),
            ):
                if isinstance(result, ToolResponse):
                    response = result

            self.assertEqual(
                response.model_dump() if response is not None else None,
                {
                    "id": "test_positional_only",
                    "state": "success",
                    "metadata": {},
                    "content": [
                        {
                            "type": "text",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                            "text": expected,
                        },
                    ],
                },
            )

    async def test_extra_keyword_before_positional_input(self) -> None:
        """An extra key leaves the matching positional slot at its default."""

        def collect(
            label: str = "default",
            value: int = 0,
            _agent_state: AgentState | None = None,
            /,
            **fields: str,
        ) -> list:
            assert _agent_state is not None
            return [label, value, _agent_state.session_id, fields]

        tool = FunctionTool(
            collect,
            input_schema={
                "type": "object",
                "properties": {"value": {"type": "integer"}},
                "additionalProperties": {"type": "string"},
            },
            is_state_injected=True,
        )
        chunk = await tool.call(
            label="extra",
            value=7,
            _agent_state=AgentState(session_id="session"),
        )
        self.assertEqual(
            chunk.model_dump(),
            {
                "id": AnyString(),
                "state": "running",
                "is_last": True,
                "metadata": {},
                "content": [
                    {
                        "type": "text",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                        "text": json.dumps(
                            ["default", 7, "session", {"label": "extra"}],
                        ),
                    },
                ],
            },
        )


class FunctionToolInputTest(IsolatedAsyncioTestCase):
    """Test inferred and explicit input schemas for function tools."""

    async def test_field_defaults_apply_when_argument_is_omitted(
        self,
    ) -> None:
        """Defaults declared through ``Field`` reach the function."""

        def annotated(
            count: Annotated[int, Field(default=3)],
            tags: Annotated[list[str], Field(default_factory=list)],
        ) -> str:
            return repr((count, tags))

        def assigned(count: int = Field(5, description="How many.")) -> str:
            return repr(count)

        self.assertEqual(
            FunctionTool(assigned).input_schema,
            {
                "properties": {
                    "count": {
                        "default": 5,
                        "description": "How many.",
                        "type": "integer",
                    },
                },
                "type": "object",
            },
        )
        for tool, args, expected in (
            (FunctionTool(annotated), {}, "(3, [])"),
            (FunctionTool(annotated), {"count": "4"}, "(4, [])"),
            (FunctionTool(assigned), {}, "5"),
            (FunctionTool(assigned), {"count": "6"}, "6"),
        ):
            with self.subTest(tool=tool.name, args=args):
                self.assertEqual(
                    await tool_results(tool, **args),
                    expected_tool_results("1", expected),
                )

    async def test_field_defaults_follow_pydantic_semantics(self) -> None:
        """Validated defaults, context factories and dropped arguments."""

        def coerce(
            count: Annotated[int, Field(default="42", validate_default=True)],
        ) -> str:
            return repr(count)

        def derived(
            x: int,
            y: Annotated[
                int, Field(default_factory=lambda data: data["x"] + 1)
            ],
        ) -> str:
            return repr((x, y))

        def assigned(count: int = Field(5)) -> str:
            return repr(count)

        class _Drop(ToolMiddlewareBase):
            """Remove ``count`` before the tool runs."""

            async def on_tool_call(  # pylint: disable=unused-argument
                self,
                tool: Any,
                input_kwargs: dict,
                next_handler: Any,
            ) -> Any:
                input_kwargs.pop("count", None)
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        for tool, args, expected in (
            (FunctionTool(coerce), {}, "42"),
            (FunctionTool(derived), {"x": 10}, "(10, 11)"),
            (FunctionTool(assigned, middlewares=[_Drop()]), {"count": 9}, "5"),
        ):
            with self.subTest(tool=tool.name, args=args):
                self.assertEqual(
                    await tool_results(tool, **args),
                    expected_tool_results("1", expected),
                )

    async def test_validation_error_names_the_invalid_argument(self) -> None:
        """The model can distinguish failures for identical annotations."""

        def transfer(source: UUID, destination: UUID) -> str:
            return "ok"

        tool = FunctionTool(transfer)
        for name in ("source", "destination"):
            with self.subTest(name=name):
                args = {
                    "source": str(UUID(int=1)),
                    "destination": str(UUID(int=2)),
                }
                args[name] = "bad"
                self.assertEqual(
                    await tool_results(tool, **args),
                    expected_tool_results(
                        "1",
                        f"Invalid argument '{name}' [type=uuid_parsing]",
                        error=True,
                    ),
                )

    async def test_nested_validation_error_locations(self) -> None:
        """Expose the public alias without nested data or custom messages."""

        def check(value: int) -> int:
            raise PydanticCustomError("blocked", "Blocked {n}", {"n": value})

        class Item(BaseModel):
            """An item with two independent validation errors."""

            uid: UUID
            count: Annotated[int, AfterValidator(check)]

        def batch(rows: Annotated[list[Item], Field(alias="items")]) -> str:
            return "ok"

        results = await tool_results(
            FunctionTool(batch),
            items=[{"uid": "bad", "count": 2}],
        )
        self.assertEqual(
            results,
            expected_tool_results(
                "1",
                "Invalid argument 'items' [type=uuid_parsing]",
                error=True,
            ),
        )

    async def test_ambiguous_positional_alias(self) -> None:
        """Neither base nor forwarding calls may silently use a default."""

        class Forward(FunctionTool):
            """Forward to the standard Python entry point."""

            async def call(self, **kwargs: Any) -> Any:
                return await super().call(**kwargs)

        tool = FunctionTool(_aliased_slot)
        for current in (
            tool,
            pickle.loads(pickle.dumps(tool)),
            Forward(_aliased_slot),
        ):
            self.assertEqual(
                await tool_results(current, number=2),
                expected_tool_results(
                    "1",
                    "Ambiguous positional argument 'number'",
                    error=True,
                ),
            )
            result = await current.call(n=2)
            self.assertEqual(
                result.model_dump(),
                expected_tool_chunk(json.dumps([5, {"n": 2}])),
            )

    async def test_alias_choices_bind_to_parameter(self) -> None:
        """Use the key advertised by the generated JSON schema."""

        def required(
            n: Annotated[
                int,
                Field(validation_alias=AliasChoices("number", "n")),
            ],
            m: Annotated[
                int,
                Field(
                    validation_alias=AliasChoices(AliasPath("count"), "m"),
                ),
            ],
        ) -> list[int]:
            return [n, m]

        self.assertEqual(
            await tool_results(FunctionTool(required), number=2, count=3),
            expected_tool_results("1", "[2, 3]"),
        )

    async def test_omitted_default_is_not_copied(self) -> None:
        """Only Python should supply an omitted mutable default."""
        default = {"lock": threading.Lock()}

        # pylint: disable-next=dangerous-default-value
        def lookup(key: str, cache: Any = default) -> str:
            self.assertIs(cache, default)
            return key

        with self.assertWarns(PydanticJsonSchemaWarning):
            tool = FunctionTool(lookup)
        self.assertEqual(
            await tool_results(tool, key="ok"),
            expected_tool_results("1", "ok"),
        )

    async def test_python_union_preserves_string(self) -> None:
        """A string matching another union member is still a Python str."""

        def lookup(key: UUID | str) -> str:
            return str(key)

        key = "07CB6ECB1FBA4DCC96698F2EF3BF6CB7"
        result = await FunctionTool(lookup)(key=key)
        self.assertEqual(result.model_dump(), expected_tool_chunk(key))

    async def test_python_call_preserves_unconverted_inputs(self) -> None:
        """Only toolkit calls apply inferred validators."""

        def lookup(key: Annotated[UUID, Field(strict=True)]) -> str:
            return type(key).__name__

        tool = FunctionTool(lookup)
        key = str(UUID(int=1))
        for entry in (tool.call, tool):
            result = await entry(key=key)
            self.assertEqual(result.model_dump(), expected_tool_chunk("str"))
        self.assertEqual(
            await tool_results(tool, key=key),
            expected_tool_results("1", "UUID"),
        )

    async def test_cyclic_python_argument(self) -> None:
        """An opaque list element may point back to the list."""

        def count(items: list[Any]) -> int:
            return len(items)

        items = []
        items.append(items)
        result = await FunctionTool(count).call(items=items)
        self.assertEqual(result.model_dump(), expected_tool_chunk("1"))

    async def test_arguments_are_converted_to_annotated_types(self) -> None:
        """The schema generated from the signature advertises the
        annotated types, so the JSON arguments reach the function as
        instances of those types."""

        class Address(BaseModel):
            """A postal address."""

            city: str
            zip_code: str

        class Unit(str, Enum):
            """A temperature unit."""

            CELSIUS = "celsius"
            FAHRENHEIT = "fahrenheit"

        received = {}

        def ship(
            address: Address,
            unit: Unit = Unit.CELSIUS,
            stops: list[Address] | None = None,
            note: Any = None,
        ) -> str:
            """Ship a parcel.

            Args:
                address: The destination.
                unit: The temperature unit.
                stops: The stops on the way.
                note: A free-form note.
            """
            received.update(address=address, unit=unit, stops=stops, note=note)
            return address.city

        tool = FunctionTool(ship)
        tool_input = {
            "address": {"city": "Kyoto", "zip_code": "600"},
            "unit": "fahrenheit",
            "stops": [{"city": "Osaka", "zip_code": "530"}],
            "note": {"fragile": True},
        }
        chunks = await tool_results(tool, **tool_input)

        self.assertEqual(chunks, expected_tool_results("1", "Kyoto"))
        self.assertEqual(
            received,
            {
                "address": Address(city="Kyoto", zip_code="600"),
                "unit": Unit.FAHRENHEIT,
                "stops": [Address(city="Osaka", zip_code="530")],
                "note": {"fragile": True},
            },
        )
        self.assertIs(received["unit"], Unit.FAHRENHEIT)

    async def test_strict_json_and_python_arguments(self) -> None:
        """Strict UUIDs accept JSON strings and preserve Python instances."""

        class Entry(BaseModel):
            """A strict model containing a UUID."""

            model_config = ConfigDict(strict=True)
            key: UUID

        received = []

        def lookup(
            key: Annotated[UUID, Field(strict=True)],
            entries: list[Entry],
        ) -> str:
            received.append((key, entries))
            return str(entries[0].key)

        key = UUID(int=1)
        entry = Entry(key=key)
        tool = FunctionTool(lookup)
        chunks = await tool_results(
            tool,
            key=str(key),
            entries=[{"key": str(key)}],
        )
        self.assertEqual(chunks, expected_tool_results("1", str(key)))
        self.assertEqual(received, [(key, [entry])])

        result = await tool.call(key=key, entries=[entry])
        self.assertEqual(result.model_dump(), expected_tool_chunk(str(key)))
        self.assertEqual(received, [(key, [entry]), (key, [entry])])
        self.assertIs(received[-1][1][0], entry)

    async def test_annotated_parameter_with_same_name_alias(self) -> None:
        """An alias matching the public parameter name accepts that key."""

        def first(tags: Annotated[list[str], Field(alias="tags")]) -> str:
            return tags[0]

        chunks = await tool_results(FunctionTool(first), tags=["a"])
        self.assertEqual(chunks, expected_tool_results("1", "a"))

    async def test_empty_schema_is_explicit(self) -> None:
        """An explicit empty schema also opts out of argument conversion."""

        def raw(data: tuple[int, ...]) -> str:
            return type(data).__name__

        tool = FunctionTool(raw, input_schema={})
        self.assertEqual(
            tool.input_schema,
            {"type": "object", "properties": {}},
        )
        self.assertEqual(
            await tool_results(tool, data=[1, 2]),
            expected_tool_results("1", "list"),
        )

    async def test_custom_schema_arguments_are_passed_as_given(self) -> None:
        """A custom schema may differ from the signature, so its arguments
        are not converted."""

        received = []

        def count(items: tuple[int, ...]) -> str:
            """Count the items."""
            received.append(items)
            return str(len(items))

        tool = FunctionTool(
            count,
            input_schema={
                "type": "object",
                "properties": {"items": {"type": "array"}},
                "required": ["items"],
            },
        )
        chunks = await tool_results(tool, items=[1, 2])
        self.assertEqual(chunks, expected_tool_results("1", "2"))
        self.assertEqual(received, [[1, 2]])

    async def test_custom_input_schema(self) -> None:
        """Test overriding the auto-extracted schema with a custom one."""

        def set_mode(mode: str) -> str:
            """Set the working mode.

            Args:
                mode: The mode to use
            """
            return f"Mode set to {mode}"

        toolkit = Toolkit(
            tools=[
                FunctionTool(
                    set_mode,
                    input_schema={
                        "type": "object",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "description": "The mode to use",
                                "enum": ["fast", "slow"],
                            },
                        },
                        "required": ["mode"],
                    },
                ),
            ],
        )

        schemas = await toolkit.get_tool_schemas()
        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "set_mode",
                        "description": "Set the working mode.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "description": "The mode to use",
                                    "enum": ["fast", "slow"],
                                },
                            },
                            "required": ["mode"],
                        },
                    },
                },
            ],
        )

    async def test_base_model_input_schema(self) -> None:
        """Test passing a pydantic BaseModel class as the input schema."""

        class SetModeInput(BaseModel):
            """The input model of the set_mode tool."""

            mode: Literal["fast", "slow"] = Field(
                description="The mode to use",
            )
            level: int = Field(
                default=5,
                ge=1,
                le=10,
                description="The level to use",
            )

        def set_mode(mode: str, level: int = 5) -> str:
            """Set the working mode."""
            return f"Mode set to {mode} at level {level}"

        toolkit = Toolkit(
            tools=[
                FunctionTool(
                    set_mode,
                    input_schema=SetModeInput,
                ),
            ],
        )

        schemas = await toolkit.get_tool_schemas()
        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "set_mode",
                        "description": "Set the working mode.",
                        "parameters": {
                            "type": "object",
                            "description": (
                                "The input model of the set_mode tool."
                            ),
                            "properties": {
                                "mode": {
                                    "type": "string",
                                    "description": "The mode to use",
                                    "enum": ["fast", "slow"],
                                },
                                "level": {
                                    "type": "integer",
                                    "description": "The level to use",
                                    "default": 5,
                                    "minimum": 1,
                                    "maximum": 10,
                                },
                            },
                            "required": ["mode"],
                        },
                    },
                },
            ],
        )

    async def test_permission(self) -> None:
        """Test the permission decision of the function tool."""

        def set_mode(mode: str) -> str:
            """Set the working mode.

            Args:
                mode: The mode to use
            """
            return f"Mode set to {mode}"

        # Ask the user by default
        self.assertEqual(
            await FunctionTool(set_mode).check_permissions(
                {"mode": "fast"},
                PermissionContext(),
            ),
            PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message="Custom function tools must be explicitly allowed "
                "by the user.",
            ),
        )

        # The given decision takes effect
        decision = PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="set_mode is always allowed.",
        )
        self.assertEqual(
            await FunctionTool(
                set_mode,
                permission=decision,
            ).check_permissions(
                {"mode": "fast"},
                PermissionContext(),
            ),
            decision,
        )


class ToolGroupTest(IsolatedAsyncioTestCase):
    """The tool group test case."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.meta_tool_description = (
            "This tool allows you to reset your equipped tools based on your "
            "current task requirements. These tools are organized into "
            "different groups, and you can activate/deactivate them "
            "by specifying the boolean values for each group in the input.\n\n"
            "**Important: The input booleans are the final state of their "
            "corresponding tool groups, not incremental changes.** Any "
            "group not explicitly set to True will be deactivated, "
            "regardless of its previous state.\n\n"
            "**Best practice**: Actively manage your tool groups——activate "
            "only what you need for the current task, and promptly "
            "deactivate groups as soon as they are no longer needed to"
            " conserve context space.\n\n"
            "This tool will return the usage instructions for the activated "
            "tool groups, which you **MUST pay attention to and follow**. "
            "You can also reuse this tool to re-check the instructions."
        )

    async def test_meta_tool(self) -> None:
        """Test creating a tool group."""
        toolkit = Toolkit()

        # Test meta tool when no groups exist
        schemas = await toolkit.get_tool_schemas()
        self.assertEqual(len(schemas), 0)

        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="group_1",
                    description="Group 1",
                ),
            ],
        )

        # The group is created successfully
        self.assertEqual(len(toolkit.tool_groups), 2)
        # The builtin meta tool is activated
        schemas = await toolkit.get_tool_schemas()

        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "reset_tools",
                        "description": self.meta_tool_description,
                        "parameters": {
                            "properties": {
                                "group_1": {
                                    "default": False,
                                    "description": "Group 1",
                                    "type": "boolean",
                                },
                            },
                            "type": "object",
                        },
                    },
                },
            ],
        )

        # Name conflict
        with self.assertRaises(ValueError):
            Toolkit(
                tool_groups=[
                    ToolGroup(
                        name="group_2",
                        description="Group 2",
                    ),
                    ToolGroup(
                        name="group_2",
                        description="Group 2",
                    ),
                ],
            )

        # A new group with tools
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="group_1",
                    description="Group 1",
                ),
                ToolGroup(
                    name="group_2",
                    description="Group 2",
                    tools=[Tool1(), Tool2()],
                    instructions="This is group 2.",
                ),
            ],
        )

        self.assertEqual(len(toolkit.tool_groups), 3)
        schemas = await toolkit.get_tool_schemas()
        self.assertListEqual(
            schemas,
            [
                {
                    "type": "function",
                    "function": {
                        "name": "reset_tools",
                        "description": self.meta_tool_description,
                        "parameters": {
                            "properties": {
                                "group_1": {
                                    "default": False,
                                    "description": "Group 1",
                                    "type": "boolean",
                                },
                                "group_2": {
                                    "default": False,
                                    "description": "Group 2",
                                    "type": "boolean",
                                },
                            },
                            "type": "object",
                        },
                    },
                },
            ],
        )

        # Active one group
        state = AgentState()
        res = toolkit.call_tool(
            ToolCallBlock(
                id="xxx",
                name="reset_tools",
                input=json.dumps({"group_2": True}),
            ),
            state,
        )

        chunk = await anext(res)
        self.assertIsInstance(chunk, ToolChunk)

        chunk = await anext(res)
        self.assertIsInstance(chunk, ToolResponse)
        self.assertDictEqual(
            chunk.model_dump(),
            {
                "id": AnyString(),
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": """The currently activated tool group(s): group_2.
<tool-instructions>
The tool instructions are a collection of suggestions, rules and notifications about how to use the tools in the activated groups.
<group name="group_2">This is group 2.</group>
</tool-instructions>""",  # noqa: E501
                    },
                ],
                "metadata": {},
                "state": "success",
            },
        )
        self.assertEqual(state.tool_context.activated_groups, ["group_2"])

        # Activate both groups
        res = toolkit.call_tool(
            ToolCallBlock(
                id="xxx",
                name="reset_tools",
                input=json.dumps({"group_2": True, "group_1": True}),
            ),
            state,
        )

        last_chunk = None
        async for chunk in res:
            last_chunk = chunk

        self.assertDictEqual(
            last_chunk.model_dump(),
            {
                "id": AnyString(),
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": """The currently activated tool group(s): group_1, group_2.
<tool-instructions>
The tool instructions are a collection of suggestions, rules and notifications about how to use the tools in the activated groups.
<group name="group_2">This is group 2.</group>
</tool-instructions>""",  # noqa: E501
                    },
                ],
                "metadata": {},
                "state": "success",
            },
        )
        self.assertEqual(
            state.tool_context.activated_groups,
            ["group_2", "group_1"],
        )

        # deactivate all groups
        res = toolkit.call_tool(
            ToolCallBlock(
                id="xxx",
                name="reset_tools",
                input=json.dumps({}),
            ),
            state,
        )

        last_chunk = None
        async for chunk in res:
            last_chunk = chunk

        self.assertDictEqual(
            last_chunk.model_dump(),
            {
                "id": AnyString(),
                "content": [
                    {
                        "type": "text",
                        "created_at": AnyString(),
                        "finished_at": None,
                        "id": AnyString(),
                        "text": "All tool groups are currently deactivated.",
                    },
                ],
                "metadata": {},
                "state": "success",
            },
        )
        self.assertEqual(state.tool_context.activated_groups, [])

    async def test_reset_tools_render_error_preserves_groups(self) -> None:
        """A failed reset leaves the previously active tools available."""
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="tasks",
                    description="Task management",
                    tools=[TaskList()],
                ),
            ],
            meta_tool_response_template="{{ groups[0].name }}",
        )
        state = AgentState()

        async def assert_reset(
            call_id: str,
            tool_input: str,
            expected_state: ToolResultState,
            expected_text: str,
        ) -> None:
            """Check the complete response for a reset request."""
            (response,) = [
                chunk
                async for chunk in toolkit.call_tool(
                    ToolCallBlock(
                        id=call_id,
                        name="reset_tools",
                        input=tool_input,
                    ),
                    state,
                )
                if isinstance(chunk, ToolResponse)
            ]
            self.assertEqual(
                response.model_dump(),
                {
                    "id": call_id,
                    "content": [
                        {
                            "type": "text",
                            "created_at": AnyString(),
                            "finished_at": None,
                            "id": AnyString(),
                            "text": expected_text,
                        },
                    ],
                    "metadata": {},
                    "state": expected_state,
                },
            )

        await assert_reset(
            "enable-tasks",
            '{"tasks": true}',
            ToolResultState.SUCCESS,
            "tasks",
        )
        self.assertEqual(state.tool_context.activated_groups, ["tasks"])
        active_schemas = await toolkit.get_tool_schemas(["tasks"])

        await assert_reset(
            "disable-tasks",
            "{}",
            ToolResultState.ERROR,
            "list object has no element 0",
        )
        self.assertEqual(state.tool_context.activated_groups, ["tasks"])
        self.assertEqual(
            await toolkit.get_tool_schemas(
                state.tool_context.activated_groups,
            ),
            active_schemas,
        )

    async def test_broken_mcp_is_skipped_not_fatal(self) -> None:
        """One unreachable MCP must not take the whole reply down with
        it: an expired token or a server that is simply down would
        otherwise end the conversation instead of just withdrawing that
        server's tools."""
        toolkit = Toolkit(
            mcps=[
                MCPClient(
                    name="broken",
                    is_stateful=False,
                    # Nothing listens on port 1; the connection is
                    # refused rather than hanging.
                    mcp_config=HttpMCPConfig(
                        url="http://127.0.0.1:1/mcp",
                        timeout=1.0,
                    ),
                ),
            ],
        )

        self.assertEqual(await toolkit.get_tool_schemas(), [])

    async def test_invalid_mcp_schema_skips_only_that_tool(self) -> None:
        """A broken descriptor must not hide its siblings or local tools."""
        client = MCPClient(
            name="catalog",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="http://mcp.invalid/mcp"),
        )
        tools = [
            mcp.types.Tool(
                name="bad",
                input_schema={"type": "object", "properties": []},
            ),
            mcp.types.Tool(name="echo", input_schema={"type": "object"}),
        ]
        client._cached_tools = tools
        toolkit = Toolkit(tools=[Tool1()], mcps=[client])
        with patch.object(
            MCPClient,
            "_discover_tools",
            return_value=tools,
        ), self.assertLogs("as", level="WARNING") as logs:
            schemas = await toolkit.get_tool_schemas()
            self.assertIsNotNone(await toolkit.get_tool("mcp__catalog__echo"))
            self.assertIsNone(await toolkit.get_tool("mcp__catalog__bad"))

        self.assertEqual(
            _tool_names(schemas),
            ["tool_1", "mcp__catalog__echo"],
        )
        self.assertIn("mcp__catalog__bad", logs.output[0])

    async def test_invalid_local_schema_still_raises(self) -> None:
        """An invalid locally registered tool is a configuration error."""
        tool = Tool1()
        tool.input_schema = {"type": "object", "properties": []}
        with self.assertRaisesRegex(ValueError, "Invalid input_schema"):
            await Toolkit(tools=[tool]).get_tool_schemas()

    async def test_disabling_mcp_tool_updates_schema_and_dispatch(
        self,
    ) -> None:
        """A live filter change is re-read for schema and call dispatch."""
        client = MCPClient(
            name="browser",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="http://localhost/mcp"),
        )
        raw = mcp.types.Tool(
            name="navigate",
            description="Navigate",
            inputSchema={"type": "object"},
        )
        client._cached_tools = [raw]
        toolkit = Toolkit(mcps=[client])

        with patch.object(
            MCPClient,
            "list_all_raw_tools",
            AsyncMock(return_value=[raw]),
        ):
            schemas = await toolkit.get_tool_schemas()
            self.assertEqual(
                schemas,
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "mcp__browser__navigate",
                            "description": "Navigate",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                            },
                        },
                    },
                ],
            )

            client.set_tool_enabled(raw.name, False)
            self.assertEqual(await toolkit.get_tool_schemas(), [])
            results = [
                result
                async for result in toolkit.call_tool(
                    ToolCallBlock(
                        id="call",
                        name="mcp__browser__navigate",
                        input=json.dumps({}),
                    ),
                    AgentState(),
                )
            ]

        self.assertEqual(
            [result.model_dump() for result in results],
            [
                {
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "ToolNotFoundError: The tool named "
                                "'mcp__browser__navigate' doesn't exist."
                            ),
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "error",
                    "is_last": True,
                    "metadata": {},
                    "id": AnyString(),
                },
                {
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "ToolNotFoundError: The tool named "
                                "'mcp__browser__navigate' doesn't exist."
                            ),
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "error",
                    "metadata": {},
                    "id": "call",
                },
            ],
        )

    async def test_local_mcp_aliases_dispatch_by_raw_name(self) -> None:
        """Reordered tools keep distinct aliases and call the raw names."""
        names = ["read.file", "read/file", "readxfile", "a" * 52, "a" * 53]
        session = AsyncMock()
        session.call_tool.return_value = mcp.types.CallToolResult(content=[])

        def catalog(raw_names: list[str]) -> Toolkit:
            return Toolkit(
                tools=[
                    MCPTool(
                        "files",
                        mcp.types.Tool(name=n, description=n, inputSchema={}),
                        session=session,
                    )
                    for n in raw_names
                ],
            )

        schemas = await catalog(names).get_tool_schemas()
        aliases = {
            s["function"]["description"]: s["function"]["name"]
            for s in schemas
        }
        self.assertEqual(set(aliases), set(names))
        self.assertEqual(len(set(aliases.values())), len(names))
        for literal in ("readxfile", "a" * 52):
            self.assertEqual(aliases[literal], f"mcp__files__{literal}")

        toolkit = catalog(names[::-1])
        for name in names:
            alias = aliases[name]
            self.assertRegex(alias, r"^[a-zA-Z0-9_-]{1,64}$")
            tool = await toolkit.check_tool_available(alias, [])
            await tool()
        self.assertEqual(
            [call.args[0] for call in session.call_tool.await_args_list],
            names,
        )

    async def test_mcp_tool_order_is_deterministic(self) -> None:
        """Reordered MCP listings produce identical tool schemas."""
        listings = iter(
            [
                ["gamma", "alpha", "beta"],
                ["beta", "gamma", "alpha"],
            ],
        )

        async def _list_tools(_: MCPClient) -> list[ToolBase]:
            """Return the next listing of the server."""
            return [NamedMCPTool(name) for name in next(listings)]

        toolkit = Toolkit(
            tools=[Tool1()],
            mcps=[
                MCPClient(
                    name="server",
                    is_stateful=False,
                    mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
                ),
            ],
        )

        with patch.object(
            MCPClient,
            "list_tools",
            autospec=True,
            side_effect=_list_tools,
        ):
            first = await toolkit.get_tool_schemas()
            second = await toolkit.get_tool_schemas()

        self.assertEqual(second, first)
        self.assertListEqual(
            _tool_names(first),
            ["tool_1", "alpha", "beta", "gamma"],
        )

    async def test_mcp_tool_sorting_preserves_client_order(self) -> None:
        """Sorting preserves MCP client and Python tool order."""
        listings = {
            "server_b": ["zeta", "eta"],
            "server_a": ["delta", "beta"],
        }

        async def _list_tools(client: MCPClient) -> list[ToolBase]:
            """Return the listing of the given server."""
            return [NamedMCPTool(name) for name in listings[client.name]]

        toolkit = Toolkit(
            tools=[Tool2(), Tool1()],
            mcps=[
                MCPClient(
                    name=name,
                    is_stateful=False,
                    mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
                )
                for name in listings
            ],
        )

        with patch.object(
            MCPClient,
            "list_tools",
            autospec=True,
            side_effect=_list_tools,
        ):
            names = _tool_names(await toolkit.get_tool_schemas())

        self.assertListEqual(
            names,
            ["tool_2", "tool_1", "eta", "zeta", "beta", "delta"],
        )

    async def test_active_mcp_clients_discover_concurrently(self) -> None:
        """Later clients can finish first without changing registration."""
        all_started = asyncio.Event()
        started = []

        async def _list_tools(client: MCPClient) -> list[ToolBase]:
            """Keep earlier clients waiting until the last one starts."""
            started.append(client.name)
            if len(started) == 3:
                all_started.set()
            await all_started.wait()
            if client.name == "broken":
                raise RuntimeError("Server unavailable")
            return [NamedMCPTool(client.name), NamedMCPTool("shared")]

        first, broken, last, inactive = [
            MCPClient(
                name=name,
                is_stateful=False,
                mcp_config=HttpMCPConfig(url="http://localhost/mcp"),
            )
            for name in ("first", "broken", "last", "inactive")
        ]
        toolkit = Toolkit(
            mcps=[first, broken],
            tool_groups=[
                ToolGroup("active", "Active", tools=[Tool1()], mcps=[last]),
                ToolGroup("off", "Inactive", mcps=[inactive]),
            ],
        )
        with patch.object(MCPClient, "list_tools", _list_tools):
            async with asyncio.timeout(2):
                tools = await toolkit._get_available_tools(["active"])

        self.assertCountEqual(started, ["first", "broken", "last"])
        self.assertEqual(
            [(name, entry.group) for name, entry in tools.items()],
            [
                ("reset_tools", "basic"),
                ("first", "basic"),
                ("shared", "active"),
                ("tool_1", "active"),
                ("last", "active"),
            ],
        )

    async def test_mcp_discovery_drains_cancelled_tasks(self) -> None:
        """Both child and caller cancellation must finish sibling cleanup."""
        for cancel_caller in (False, True):
            with self.subTest(cancel_caller=cancel_caller):
                async with asyncio.timeout(2):
                    await self._check_mcp_cancellation(cancel_caller)

    async def _check_mcp_cancellation(self, cancel_caller: bool) -> None:
        """Cancel discovery while another client is waiting for a reply."""
        started = asyncio.Event()
        closing = asyncio.Event()
        cleaned = asyncio.Event()
        blocked = asyncio.Event()

        async def _list_tools(client: MCPClient) -> list[ToolBase]:
            """Simulate a client with asynchronous connection cleanup."""
            if client.name == "first":
                await started.wait()
                if not cancel_caller:
                    raise asyncio.CancelledError("client")
                await blocked.wait()
            else:
                started.set()
                try:
                    await blocked.wait()
                finally:
                    closing.set()
                    await asyncio.sleep(0)
                    cleaned.set()
            return []

        toolkit = Toolkit(
            mcps=[
                MCPClient(
                    name=name,
                    is_stateful=False,
                    mcp_config=HttpMCPConfig(url="http://localhost/mcp"),
                )
                for name in ("first", "sibling")
            ],
        )
        with patch.object(MCPClient, "list_tools", _list_tools):
            discovery = asyncio.create_task(toolkit.get_tool_schemas())
            try:
                await started.wait()
                if cancel_caller:
                    discovery.cancel("caller")
                    await closing.wait()
                    discovery.cancel("during cleanup")
                with self.assertRaises(asyncio.CancelledError) as ctx:
                    await discovery
                self.assertEqual(
                    ctx.exception.args,
                    ("caller" if cancel_caller else "client",),
                )
                self.assertTrue(cleaned.is_set())
            finally:
                blocked.set()

    async def test_anyio_timeout_drains_mcp_discovery(self) -> None:
        """Repeated cancellation must not interrupt transport cleanup."""
        clients = [
            MCPClient(
                name=name,
                is_stateful=False,
                mcp_config=HttpMCPConfig(url="http://localhost/mcp"),
            )
            for name in ("first", "second")
        ]
        toolkit = Toolkit(mcps=clients)
        started = []
        closed = []

        async def _fetch_tools(client: MCPClient) -> list[mcp.types.Tool]:
            """Expire the caller's deadline once both fetches are running."""
            started.append(client.name)
            if len(started) == len(clients):
                scope.deadline = anyio.current_time()
            try:
                await asyncio.Event().wait()
            finally:
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0.01)
                    closed.append(client.name)
            return []

        with patch.object(MCPClient, "_fetch_tools", _fetch_tools):
            with anyio.move_on_after(2) as scope:
                await toolkit.get_tool_schemas()

        self.assertTrue(scope.cancelled_caught)
        self.assertCountEqual(closed, ["first", "second"])
        self.assertEqual(
            [(c._discovery_task, c._discovery_waiters) for c in clients],
            [(None, 0), (None, 0)],
        )

    async def test_check_tool_available_distinguishes_inactive_group(
        self,
    ) -> None:
        """A tool in an inactive group raises ToolGroupInactiveError with
        the activation hint (matching call_tool), while an unregistered
        name still raises ToolNotFoundError."""
        toolkit = Toolkit(
            tool_groups=[
                ToolGroup(
                    name="group_1",
                    description="Group 1",
                    tools=[Tool1()],
                ),
            ],
        )

        # Inactive group -> the agent-facing check names the group and
        # the meta tool, instead of claiming the tool doesn't exist.
        with self.assertRaises(ToolGroupInactiveError) as ctx:
            await toolkit.check_tool_available("tool_1", [])
        self.assertIn("group_1", str(ctx.exception))
        self.assertIn(
            toolkit.builtin_meta_tool.tool.name,
            str(ctx.exception),
        )

        # Activated group -> resolves normally.
        tool = await toolkit.check_tool_available("tool_1", ["group_1"])
        self.assertEqual(tool.name, "tool_1")

        # Unregistered name -> still not found.
        with self.assertRaises(ToolNotFoundError):
            await toolkit.check_tool_available("no_such_tool", [])


class RemoveTitleFieldTest(TestCase):
    """Unit tests for _remove_title_field."""

    def setUp(self) -> None:
        from agentscope.tool._utils import _remove_title_field

        self.fn = _remove_title_field

    def test_removes_top_level_title(self) -> None:
        """The top level title field must be removed."""
        schema = {"title": "Root", "type": "object", "properties": {}}
        self.fn(schema)
        self.assertNotIn("title", schema)

    def test_removes_property_titles(self) -> None:
        """Titles inside properties must be removed."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "name": {"title": "Name", "type": "string"},
            },
        }
        self.fn(schema)
        self.assertNotIn("title", schema["properties"]["name"])

    def test_removes_defs_titles(self) -> None:
        """Titles inside $defs must be recursively stripped."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/MyModel"}},
            "$defs": {
                "MyModel": {
                    "title": "MyModel",
                    "type": "object",
                    "properties": {
                        "val": {"title": "Val", "type": "string"},
                    },
                },
            },
        }
        self.fn(schema)

        self.assertDictEqual(
            schema,
            {
                "type": "object",
                "properties": {"x": {"$ref": "#/$defs/MyModel"}},
                "$defs": {
                    "MyModel": {
                        "type": "object",
                        "properties": {
                            "val": {"type": "string"},
                        },
                    },
                },
            },
        )

    def test_does_not_mutate_non_dict_defs(self) -> None:
        """Boolean schema values inside $defs should not raise."""
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {},
            "$defs": {"AlwaysTrue": True},
        }
        self.fn(schema)
        self.assertEqual(schema["$defs"]["AlwaysTrue"], True)
