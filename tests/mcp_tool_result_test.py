# -*- coding: utf-8 -*-
"""Tests for keeping the MCP tool result content that carries the payload."""
import base64
import json
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

import mcp.types
from utils import AnyString

from agentscope.message import ToolCallBlock
from agentscope.state import AgentState
from agentscope.tool import MCPTool, Toolkit, ToolResponse


_PNG_BASE64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")


class _FakeSession:
    """A ClientSession stand-in that replays one prepared result."""

    def __init__(self, result: mcp.types.CallToolResult) -> None:
        self.result = result
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(  # pylint: disable=unused-argument
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | None = None,
        progress_callback: Any | None = None,
    ) -> mcp.types.CallToolResult:
        """Record the call and return the prepared result."""
        self.calls.append((name, arguments or {}))
        return self.result


def _tool(
    result: mcp.types.CallToolResult,
) -> MCPTool:
    """Build a stateful MCP tool backed by a fake session."""
    tool_definition = mcp.types.Tool(
        name="get_weather",
        description="Read the current weather of a city.",
        input_schema={
            "type": "object",
            "properties": {"city": {"type": "string"}},
        },
        output_schema={
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "temperature_c": {"type": "number"},
            },
        },
    )
    return MCPTool(
        mcp_name="weather",
        tool=tool_definition,
        session=_FakeSession(result),
    )


class MCPStructuredResultTest(IsolatedAsyncioTestCase):
    """The model must not lose a result that only lives in
    ``structuredContent``."""

    async def test_embedded_resource_preserves_json_field_names(self) -> None:
        """Embedded resource text retains snake-case fields and metadata."""
        resource = {
            "uri": "https://example.com/report.txt",
            "mime_type": "text/plain",
            "meta": {"source": "report"},
            "text": "Report content",
        }
        chunk = await _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.EmbeddedResource(
                        type="resource",
                        resource=mcp.types.TextResourceContents(**resource),
                    ),
                ],
            ),
        )()
        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(resource, indent=2),
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_direct_call_preserves_json_text_items(self) -> None:
        """Each JSON text item can be parsed independently."""
        items = [{"a": 1}, {"a": 2}]
        tool = _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.TextContent(type="text", text=json.dumps(item))
                    for item in items
                ],
            ),
        )

        chunk = await tool()
        self.assertEqual(
            [json.loads(block.text) for block in chunk.content],
            items,
        )

    async def test_direct_call_preserves_text_resources(self) -> None:
        """Each embedded resource remains an independently readable object."""
        resources = [
            mcp.types.TextResourceContents(uri=uri, text=uri)
            for uri in ("file:///first.txt", "file:///second.txt")
        ]
        tool = _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.EmbeddedResource(type="resource", resource=item)
                    for item in resources
                ],
            ),
        )

        chunk = await tool()
        self.assertEqual(
            [json.loads(block.text) for block in chunk.content],
            [item.model_dump(mode="json") for item in resources],
        )

    async def test_embedded_blob_preserves_data_and_media_type(self) -> None:
        """Keep the blob even when the server omits its MIME type."""
        for fields, expected_type in (
            ({"mime_type": "image/png"}, "image/png"),
            ({}, "application/octet-stream"),
        ):
            with self.subTest(mime_type=fields.get("mime_type")):
                resource = mcp.types.BlobResourceContents(
                    uri="file:///scan.png",
                    blob=_PNG_BASE64,
                    **fields,
                )
                result = mcp.types.CallToolResult(
                    content=[
                        mcp.types.EmbeddedResource(
                            type="resource",
                            resource=resource,
                        ),
                    ],
                )
                chunk = await _tool(result)()
                self.assertEqual(
                    chunk.model_dump(),
                    {
                        "content": [
                            {
                                "type": "data",
                                "id": AnyString(),
                                "source": {
                                    "type": "base64",
                                    "data": _PNG_BASE64,
                                    "media_type": expected_type,
                                },
                                "name": None,
                                "created_at": AnyString(),
                                "finished_at": None,
                            },
                        ],
                        "state": "running",
                        "is_last": True,
                        "metadata": {},
                        "id": AnyString(),
                    },
                )

    async def test_structured_result_is_kept_when_content_is_empty(
        self,
    ) -> None:
        """A structured-only result reaches the model as JSON text."""
        structured = {"city": "Paris", "temperature_c": 21.5}
        chunk = await _tool(
            mcp.types.CallToolResult(
                content=[],
                structured_content=structured,
            ),
        )(city="Paris")

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": '{"city": "Paris", "temperature_c": 21.5}',
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_existing_text_content_is_preserved(self) -> None:
        """Existing text is preserved without appending structured JSON."""
        chunk = await _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.TextContent(type="text", text="21.5C in Paris"),
                ],
                structured_content={"city": "Paris", "temperature_c": 21.5},
            ),
        ).call(city="Paris")

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": "21.5C in Paris",
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_structured_result_is_kept_next_to_media(self) -> None:
        """Media-only content keeps the structured payload as well."""
        structured = {"city": "Paris", "temperature_c": 21.5}
        chunk = await _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.ImageContent(
                        type="image",
                        data=_PNG_BASE64,
                        mime_type="image/png",
                    ),
                ],
                structured_content=structured,
            ),
        ).call(city="Paris")

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "data",
                        "source": {
                            "type": "base64",
                            "data": _PNG_BASE64,
                            "media_type": "image/png",
                        },
                        "name": None,
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                    {
                        "type": "text",
                        "text": '{"city": "Paris", "temperature_c": 21.5}',
                        "id": AnyString(),
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_empty_result_without_structured_content_stays_empty(
        self,
    ) -> None:
        """Nothing is invented when the server returned no result at all."""
        chunk = await _tool(
            mcp.types.CallToolResult(content=[]),
        ).call(city="Paris")

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [],
                "state": "running",
                "is_last": True,
                "metadata": {},
                "id": AnyString(),
            },
        )

    async def test_error_result_keeps_state_and_payload(self) -> None:
        """An error result keeps its state and still carries the payload."""
        structured = {"error": "unknown city"}
        chunk = await _tool(
            mcp.types.CallToolResult(
                content=[],
                structured_content=structured,
                is_error=True,
            ),
        ).call(city="Atlantis")

        self.assertEqual(
            chunk.model_dump(),
            {
                "content": [
                    {
                        "type": "text",
                        "text": '{"error": "unknown city"}',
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
        )

    async def test_text_items_stay_apart_in_the_tool_response(self) -> None:
        """Each text item is a value of its own, e.g. one item per element
        of a list returned by the server, so the toolkit must not glue the
        items together when it accumulates the tool response."""
        tool = _tool(
            mcp.types.CallToolResult(
                content=[
                    mcp.types.TextContent(type="text", text="report.pdf"),
                    mcp.types.TextContent(type="text", text="notes.md"),
                    mcp.types.TextContent(type="text", text="data.csv"),
                ],
            ),
        )
        call = ToolCallBlock(
            id="call_1",
            name=tool.name,
            input='{"city": "Paris"}',
        )
        toolkit = Toolkit(tools=[tool])
        expected = "report.pdf\nnotes.md\ndata.csv"
        expected_response = {
            "content": [
                {
                    "type": "text",
                    "text": expected,
                    "id": AnyString(),
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
            "state": "success",
            "metadata": {},
            "id": "call_1",
        }
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                tool.stream_progress = streaming
                chunk, response = [
                    item
                    async for item in toolkit.call_tool(call, AgentState())
                ]
                self.assertEqual(
                    "".join(block.text for block in chunk.content),
                    expected,
                )
                self.assertIsInstance(response, ToolResponse)
                self.assertEqual(response.model_dump(), expected_response)
