# -*- coding: utf-8 -*-
"""The MCP client test module in agentscope."""
import asyncio
from multiprocessing import Process
from unittest.async_case import IsolatedAsyncioTestCase

from mcp.server import MCPServer
from mcp.types import EmbeddedResource, ResourceLink, TextResourceContents

from agentscope.mcp import MCPClient, HttpMCPConfig


async def tool_1(arg1: str, arg2: list[int]) -> str:
    """A test tool function.

    Args:
        arg1 (`str`):
            The first argument named arg1.
        arg2 (`list[int]`):
            The second argument named arg2.
    """
    return f"arg1: {arg1}, arg2: {arg2}"


async def tool_2() -> list:
    """Return embedded text and two named resource links."""
    return [
        EmbeddedResource(
            type="resource",
            resource=TextResourceContents(
                uri="file://tmp.txt",
                mime_type="text/plain",
                text="test content",
            ),
        ),
        ResourceLink(
            name="quarterly report",
            uri="https://example.com/report",
            mime_type="application/pdf",
        ),
        ResourceLink(name="notes", uri="https://example.com/notes"),
    ]


def setup_server() -> None:
    """Set up the streamable HTTP MCP server."""
    server = MCPServer("StreamableHTTP")
    server.tool(description="A test tool function.")(tool_1)
    server.tool(
        description="A test tool function with embedded resource.",
    )(tool_2)
    server.run(transport="streamable-http", port=8002)


class StreamableHttpMCPClientTest(IsolatedAsyncioTestCase):
    """Test class for streamable HTTP MCP client."""

    async def asyncTearDown(self) -> None:
        """Tear down the test environment."""
        while self.process.is_alive():
            self.process.terminate()
            await asyncio.sleep(5)

    async def asyncSetUp(self) -> None:
        """Set up the test environment."""
        self.port = 8002
        self.process = Process(target=setup_server)
        self.process.start()
        await asyncio.sleep(10)

    async def test_streamable_http_stateless_client(self) -> None:
        """Test the MCP server connection functionality."""

        # Test stateless client (is_stateful=False)
        client = MCPClient(
            name="test_streamable_http_stateless_client",
            is_stateful=False,
            mcp_config=HttpMCPConfig(
                type="http_mcp",
                url=f"http://127.0.0.1:{self.port}/mcp",
            ),
        )

        my_tool_1 = await client.get_tool("tool_1")
        res_1 = await my_tool_1(arg1="123", arg2=[1, 2, 3])
        self.assertEqual(
            res_1.content[0].text,
            "arg1: 123, arg2: [1, 2, 3]",
        )

        res_2 = await my_tool_1(arg1="345", arg2=[4, 5, 6])
        self.assertEqual(
            res_2.content[0].text,
            "arg1: 345, arg2: [4, 5, 6]",
        )

        # Test stateful client (is_stateful=True)
        client = MCPClient(
            name="test_streamable_http_stateful_client",
            is_stateful=True,
            mcp_config=HttpMCPConfig(
                type="http_mcp",
                url=f"http://127.0.0.1:{self.port}/mcp",
            ),
        )

        self.assertFalse(client.is_connected)
        await client.connect()

        self.assertTrue(client.is_connected)

        my_tool_1 = await client.get_tool("tool_1")
        res_3 = await my_tool_1(arg1="12", arg2=[1, 2])
        self.assertEqual(
            res_3.content[0].text,
            "arg1: 12, arg2: [1, 2]",
        )

        res_4 = await my_tool_1(arg1="34", arg2=[4, 5])
        self.assertEqual(
            res_4.content[0].text,
            "arg1: 34, arg2: [4, 5]",
        )

        await client.close()
        self.assertFalse(client.is_connected)

    async def test_embedded_content(self) -> None:
        """Preserve embedded text and named links over Streamable HTTP."""
        # Test with stateless client (is_stateful=False)
        client = MCPClient(
            name="test_embedded_content",
            is_stateful=False,
            mcp_config=HttpMCPConfig(
                type="http_mcp",
                url=f"http://127.0.0.1:{self.port}/mcp",
            ),
        )

        my_tool_2 = await client.get_tool("tool_2")
        res = await my_tool_2()
        self.assertEqual(
            res.content[0].text,
            """{
  "uri": "file://tmp.txt",
  "mime_type": "text/plain",
  "meta": null,
  "text": "test content"
}""",
        )
        self.assertEqual(
            [
                block.model_dump(
                    mode="json",
                    exclude={"id", "created_at", "finished_at"},
                )
                for block in res.content[1:]
            ],
            [
                {
                    "type": "data",
                    "name": "quarterly report",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/report",
                        "media_type": "application/pdf",
                    },
                },
                {
                    "type": "data",
                    "name": "notes",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/notes",
                        "media_type": "application/octet-stream",
                    },
                },
            ],
        )
