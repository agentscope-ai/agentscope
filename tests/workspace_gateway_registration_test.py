# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Sandbox gateway registration races across host request lifetimes."""
import asyncio
import base64
import json
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
import mcp.types
from fastapi import FastAPI

from agentscope.app._router import _workspace as routes
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.workspace import DockerWorkspace
from agentscope.workspace._gateway_client import GatewayClient
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


class GatewayRegistrationTest(IsolatedAsyncioTestCase):
    """Drive the host and gateway HTTP routes through an in-memory shim."""

    async def asyncSetUp(self) -> None:
        self.scope = {"agent_id": "a", "session_id": "s"}
        self.state = _State()
        self.cleanup = asyncio.Event()
        self.release = asyncio.Event()
        self.posts: list[int] = []
        files: dict[str, bytes] = {}
        gateway = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_build_app(self.state),
                ),
            ),
        )

        async def relay(argv: list[str], **_: object) -> SimpleNamespace:
            method, url, path = argv[3:6]
            response = await gateway.request(
                method,
                url,
                content=files.get(path),
            )
            if method == "POST":
                self.posts.append(response.status_code)
            envelope = {
                "status": response.status_code,
                "body": base64.b64encode(response.content).decode(),
            }
            return SimpleNamespace(exit_code=0, stdout=json.dumps(envelope))

        async def delete(path: str) -> None:
            self.cleanup.set()
            await self.release.wait()
            del files[path]

        backend = Mock(
            exec_shell=relay,
            write_file=AsyncMock(side_effect=files.__setitem__),
            delete_path=delete,
        )
        self.spec = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://files.invalid"),
        )
        self.ws = DockerWorkspace(default_mcps=[self.spec])
        self.ws._gateway = GatewayClient(backend, 5600)
        self.addAsyncCleanup(self.ws.close)
        self.enterContext(
            patch.object(
                MCPClient,
                "_discover_tools",
                AsyncMock(
                    return_value=[mcp.types.Tool(name="read", inputSchema={})],
                ),
            ),
        )
        app = FastAPI()
        app.include_router(routes.workspace_router)
        service = Mock(resolve=AsyncMock(return_value=self.ws))
        app.dependency_overrides[
            routes.get_workspace_service
        ] = lambda: service
        app.dependency_overrides[routes.get_current_user_id] = lambda: "user"
        self.host = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://host",
            ),
        )

    async def toggle(self) -> httpx.Response:
        """Disable one tool via the public PATCH endpoint."""
        return await self.host.patch(
            "/workspace/mcp/files/tools",
            params=self.scope,
            json={"tool_name": "read", "enabled": False},
        )

    async def timeout_after_post(self) -> None:
        """Let the host deadline expire after the gateway accepts the POST."""
        with patch.object(routes, "_MCP_DISCOVERY_TIMEOUT_SECONDS", 0.05):
            response = await self.toggle()
        self.assertEqual(
            (response.status_code, self.cleanup.is_set(), self.posts),
            (503, True, [200]),
        )

    async def test_patch_retry_reuses_registration(self) -> None:
        """A list and a PATCH retry share the original upstream client."""
        await self.timeout_after_post()
        original = self.state.clients[("a", "s")]["files"]
        listing = asyncio.create_task(self.ws.list_mcps(**self.scope))
        await asyncio.sleep(0)
        self.assertFalse(listing.done())
        self.release.set()
        (proxy,) = await listing
        retry = await self.toggle()
        listed = await self.ws.list_mcps(**self.scope)
        self.assertEqual(
            (
                retry.status_code,
                [(c.name, c.disable_tools) for c in listed],
                self.posts,
            ),
            (204, [("files", ["read"])], [200]),
        )
        self.assertIs(self.state.clients[("a", "s")]["files"], original)
        self.assertIs(listed[0], proxy)

    async def test_remove_then_replace_pending_registration(self) -> None:
        """Finish the old POST and DELETE before admitting its replacement."""
        await self.timeout_after_post()
        remove = asyncio.create_task(self.ws.remove_mcp("files", **self.scope))
        await asyncio.sleep(0)
        self.assertFalse(remove.done())
        self.release.set()
        await remove
        self.assertEqual(self.state.clients, {})
        replacement = self.spec.model_copy(
            update={"mcp_config": HttpMCPConfig(url="https://other.invalid")},
        )
        added = await self.ws.add_mcp(replacement, **self.scope)
        self.assertIs(
            await self.ws.get_mcp_client("files", **self.scope),
            added,
        )
        self.assertEqual(
            (self.state.clients[("a", "s")]["files"].mcp_config, self.posts),
            (replacement.mcp_config, [200, 200]),
        )

    async def test_conflict_is_not_adopted_and_can_be_retried(self) -> None:
        """A failed POST leaves the remote owner intact and frees the slot."""
        self.release.set()
        self.state.clients[("a", "s")] = {"files": self.spec}
        conflict = await self.toggle()
        self.assertIs(self.state.clients[("a", "s")]["files"], self.spec)
        self.state.clients.clear()
        retry = await self.toggle()
        self.assertEqual(
            (conflict.status_code, retry.status_code, self.posts),
            (503, 204, [409, 200]),
        )

    async def test_close_retires_pending_registration(self) -> None:
        """Shutdown drains registration tasks before detaching the sandbox."""
        await self.timeout_after_post()
        await asyncio.wait_for(self.ws.close(), timeout=1)
        self.assertEqual(
            (self.ws._registrations, await self.ws.list_mcps(**self.scope)),
            ({}, []),
        )

    async def test_cancelled_purge_preserves_pending_registration(
        self,
    ) -> None:
        """A second purge can still close the proxy after the first leaves."""
        await self.timeout_after_post()
        purge = asyncio.create_task(self.ws.purge_session(**self.scope))
        await asyncio.sleep(0)
        purge.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await purge
        self.release.set()
        await self.ws.purge_session(**self.scope)
        self.assertEqual((self.state.clients, self.posts), ({}, [200]))

    async def test_pending_registration_counts_towards_capacity(self) -> None:
        """Eviction completes the old DELETE before the next POST."""
        self.spec.is_stateful = True
        self.ws.max_live_stateful_mcps = 1
        other = {"agent_id": "a", "session_id": "other"}
        with patch.object(MCPClient, "connect", AsyncMock()):
            await self.timeout_after_post()
            lookup = asyncio.create_task(
                self.ws.get_mcp_client("files", **other),
            )
            await asyncio.sleep(0)
            self.assertFalse(lookup.done())
            self.release.set()
            proxy = await lookup
        self.assertEqual(
            (proxy.name, list(self.state.clients), self.posts),
            ("files", [("a", "other")], [200, 200]),
        )
