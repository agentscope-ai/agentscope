# -*- coding: utf-8 -*-
"""Exercise MCP catalog reuse across one Agent reasoning-acting round."""
import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import mcp.types
from utils import MockModel

from agentscope.agent import Agent
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    UserMsg,
)
from agentscope.model import ChatResponse
from agentscope.tool import Toolkit
from agentscope.mcp._mcp_client import _StatelessToolConnection


def _sdk() -> AsyncMock:
    sdk = AsyncMock()
    sdk.__aenter__.return_value = sdk
    sdk.list_tools.return_value = mcp.types.ListToolsResult(
        tools=[
            mcp.types.Tool(
                name="echo",
                input_schema={"type": "object"},
                annotations=mcp.types.ToolAnnotations(
                    read_only_hint=True,
                ),
            ),
        ],
    )
    sdk.call_tool.return_value = mcp.types.CallToolResult(
        content=[
            mcp.types.TextContent(type="text", text="ok"),
        ],
    )
    return sdk


class AgentMCPDiscoveryScopeTest(IsolatedAsyncioTestCase):
    """Keep unchanged MCP catalogs local to their reasoning round."""

    async def test_each_reply_discovers_once(self) -> None:
        """Preparation reuses one catalog without caching across replies."""
        sdk = _sdk()
        client = MCPClient(
            name="example",
            is_stateful=False,
            trust_annotations=True,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        model = MockModel(context_size=100000)
        model.set_responses(
            [
                ChatResponse(
                    content=[TextBlock(text="ok")],
                    is_last=True,
                ),
                ChatResponse(
                    content=[TextBlock(text="again")],
                    is_last=True,
                ),
            ],
        )
        agent = Agent(
            "agent",
            "test",
            model,
            toolkit=Toolkit(mcps=[client]),
        )

        with patch.object(
            MCPClient,
            "_create_sdk_client",
            return_value=sdk,
        ):
            await agent.reply(UserMsg("user", "hello"))
            await agent.reply(UserMsg("user", "hello again"))

        self.assertEqual(sdk.list_tools.await_count, 2)

    async def test_batch_reuses_catalog_but_next_round_refreshes(self) -> None:
        """Concurrent calls reuse the round while the next one refreshes."""
        sdk = _sdk()
        client = MCPClient(
            name="example",
            is_stateful=False,
            trust_annotations=True,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        model = MockModel(context_size=100000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call-1",
                            name="mcp__example__echo",
                            input="{}",
                        ),
                        ToolCallBlock(
                            id="call-2",
                            name="mcp__example__echo",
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
        agent = Agent(
            "agent",
            "test",
            model,
            toolkit=Toolkit(mcps=[client]),
        )

        with patch.object(
            MCPClient,
            "_create_sdk_client",
            return_value=sdk,
        ), patch.object(
            _StatelessToolConnection,
            "bind",
            return_value=lambda: sdk,
        ):
            await agent.reply(UserMsg("user", "run both"))

        self.assertEqual(sdk.list_tools.await_count, 2)
        self.assertEqual(sdk.call_tool.await_count, 2)

    async def test_cancelled_round_releases_catalog(self) -> None:
        """A cancelled generator must leave no catalog in the caller's task."""
        sdk = _sdk()
        toolkit = Toolkit(
            mcps=[
                MCPClient(
                    name="example",
                    is_stateful=False,
                    trust_annotations=True,
                    mcp_config=HttpMCPConfig(
                        url="https://example.invalid/mcp",
                    ),
                ),
            ],
        )
        agent = Agent(
            "agent",
            "test",
            MockModel(context_size=100000),
            toolkit=toolkit,
        )

        async def cancel_after_discovery() -> None:
            await toolkit.get_tool_schemas()
            raise asyncio.CancelledError()

        with patch.object(
            MCPClient,
            "_create_sdk_client",
            return_value=sdk,
        ), patch.object(
            agent,
            "compress_context",
            side_effect=cancel_after_discovery,
        ):
            with self.assertRaises(asyncio.CancelledError):
                # pylint: disable-next=protected-access
                async for _ in agent._reply_impl(
                    UserMsg("user", "hello"),
                    open_tools={},
                ):
                    pass
            await toolkit.get_tool_schemas()

        self.assertEqual(sdk.list_tools.await_count, 2)

    async def test_invalidation_replaces_a_scoped_catalog(self) -> None:
        """A header invalidation bypasses the scoped snapshot."""
        sdk = _sdk()
        sdk.list_tools.side_effect = [
            mcp.types.ListToolsResult(
                tools=[
                    mcp.types.Tool(
                        name="first",
                        input_schema={"type": "object"},
                    ),
                ],
            ),
            mcp.types.ListToolsResult(
                tools=[
                    mcp.types.Tool(
                        name="second",
                        input_schema={"type": "object"},
                    ),
                ],
            ),
            mcp.types.ListToolsResult(
                tools=[
                    mcp.types.Tool(
                        name="third",
                        input_schema={"type": "object"},
                    ),
                ],
            ),
        ]
        client = MCPClient(
            name="example",
            is_stateful=False,
            trust_annotations=True,
            mcp_config=HttpMCPConfig(url="https://example.invalid/mcp"),
        )
        toolkit = Toolkit(mcps=[client])

        with patch.object(
            MCPClient,
            "_create_sdk_client",
            return_value=sdk,
        ):
            with toolkit.tool_discovery_scope():
                first = await toolkit.get_tool_schemas()
                repeated = await toolkit.get_tool_schemas()
                await client.set_runtime_headers({"X-Tenant": "B"})
                refreshed = await toolkit.get_tool_schemas()

            next_round = await toolkit.get_tool_schemas()

        self.assertEqual(
            [
                [entry["function"]["name"] for entry in round_names]
                for round_names in (
                    first,
                    repeated,
                    refreshed,
                    next_round,
                )
            ],
            [
                ["mcp__example__first"],
                ["mcp__example__first"],
                ["mcp__example__second"],
                ["mcp__example__third"],
            ],
        )
        self.assertEqual(sdk.list_tools.await_count, 3)


if __name__ == "__main__":
    import unittest

    unittest.main()
