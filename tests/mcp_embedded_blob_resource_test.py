# -*- coding: utf-8 -*-
"""MCP ``EmbeddedResource`` blocks that carry binary content.

``EmbeddedResource.resource`` is either ``TextResourceContents`` or
``BlobResourceContents``. The text half becomes a ``TextBlock``; the blob
half carries the same base64 payload an ``ImageContent`` block does, so it
has to reach the model as a ``DataBlock`` rather than be dropped.
"""
import base64
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase

import mcp.types
from utils import AnyString

from agentscope.tool import MCPTool

_PNG_BASE64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")


class _FakeSession:
    """A ``ClientSession`` stand-in that replays one prepared result."""

    def __init__(self, result: mcp.types.CallToolResult) -> None:
        self.result = result

    async def call_tool(  # pylint: disable=unused-argument
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        read_timeout_seconds: float | None = None,
        progress_callback: Any | None = None,
    ) -> mcp.types.CallToolResult:
        """Return the prepared result without opening a connection."""
        return self.result


def _tool(result: mcp.types.CallToolResult) -> MCPTool:
    """Build a stateful MCP tool backed by a fake session."""
    return MCPTool(
        mcp_name="files",
        tool=mcp.types.Tool(
            name="get_file",
            description="Return one file.",
            input_schema={"type": "object", "properties": {}},
        ),
        session=_FakeSession(result),
    )


def _blob_result(mime_type: str | None) -> mcp.types.CallToolResult:
    """One tool result whose whole answer is an embedded binary resource."""
    resource: dict[str, Any] = {
        "uri": "file://scan.png",
        "blob": _PNG_BASE64,
    }
    if mime_type is not None:
        resource["mime_type"] = mime_type
    return mcp.types.CallToolResult(
        content=[
            mcp.types.EmbeddedResource(
                type="resource",
                resource=mcp.types.BlobResourceContents(**resource),
            ),
        ],
    )


class MCPEmbeddedBlobResourceTest(IsolatedAsyncioTestCase):
    """A binary embedded resource must not arrive as an empty result."""

    async def test_blob_resource_becomes_a_data_block(self) -> None:
        """The base64 payload and its media type survive the conversion."""
        chunk = await _tool(_blob_result("image/png"))()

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
                            "media_type": "image/png",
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

    async def test_blob_resource_without_mime_type_still_converts(
        self,
    ) -> None:
        """An unknown media type falls back, the payload is still kept."""
        chunk = await _tool(_blob_result(None))()
        content = chunk.model_dump()["content"]

        self.assertEqual(len(content), 1)
        self.assertEqual(
            content[0]["source"],
            {
                "type": "base64",
                "data": _PNG_BASE64,
                "media_type": "application/octet-stream",
            },
        )
