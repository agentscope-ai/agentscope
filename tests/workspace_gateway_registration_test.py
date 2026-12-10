# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Sandbox gateway registration races across host request lifetimes."""
import asyncio
import base64
import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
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
        self.registration_ids: list[str | None] = []
        self.drop_request = False
        self.drop_response = False
        files: dict[str, bytes] = {}
        self.gateway = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_build_app(self.state),
                ),
                base_url="http://gateway",
            ),
        )

        async def relay(argv: list[str], **_: object) -> SimpleNamespace:
            method, url, path = argv[3:6]
            if method == "POST":
                params = parse_qs(urlsplit(url).query)
                self.registration_ids.append(
                    params.get("registration_id", [None])[0],
                )
                if self.drop_request:
                    self.drop_request = False
                    raise TimeoutError("Request did not reach gateway")
            response = await self.gateway.request(
                method,
                url,
                content=files.get(path),
            )
            if method == "POST":
                self.posts.append(response.status_code)
                if self.drop_response:
                    self.drop_response = False
                    raise TimeoutError("Gateway response was lost")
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

    async def test_lost_registration_response(self) -> None:
        """Retry an acknowledged gateway POST without a second handshake."""
        self.release.set()
        self.drop_response = True
        self.spec.is_stateful = True
        with patch.object(MCPClient, "connect", AsyncMock()) as connect:
            first = await self.toggle()
            original = self.state.clients[("a", "s")]["files"]
            retry = await self.toggle()
            connect.assert_awaited_once_with()
        self.assertEqual(
            (first.status_code, retry.status_code, self.posts),
            (503, 204, [200, 200]),
        )
        self.assertIs(self.state.clients[("a", "s")]["files"], original)
        self.assertIsNotNone(self.registration_ids[0])
        self.assertEqual(self.registration_ids, [self.registration_ids[0]] * 2)
        (proxy,) = await self.ws.list_mcps(**self.scope)
        self.assertEqual(
            (proxy.name, proxy.disable_tools),
            ("files", ["read"]),
        )

    async def test_lost_registration_request(self) -> None:
        """The same retry also works when the first POST never arrived."""
        self.release.set()
        self.drop_request = True
        first = await self.toggle()
        self.assertEqual((first.status_code, self.state.clients), (503, {}))
        retry = await self.toggle()
        self.assertEqual((retry.status_code, self.posts), (204, [200]))
        self.assertIsNotNone(self.registration_ids[0])
        self.assertEqual(self.registration_ids, [self.registration_ids[0]] * 2)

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
        self.assertNotEqual(self.registration_ids[0], self.registration_ids[1])

    async def test_remove_unconfirmed_registration(self) -> None:
        """Removal can retire its lost POST before a new registration."""
        self.release.set()
        self.drop_response = True
        self.assertEqual((await self.toggle()).status_code, 503)
        await self.ws.remove_mcp("files", **self.scope)
        self.assertEqual(
            (self.state.clients, self.state.registrations),
            ({}, {}),
        )
        await self.ws.add_mcp(self.spec, **self.scope)
        self.assertEqual(self.posts, [200, 200])
        self.assertNotEqual(self.registration_ids[0], self.registration_ids[1])

    async def test_remove_does_not_claim_another_registration(self) -> None:
        """A lost request gives the host no rights to another registration."""
        self.release.set()
        self.state.clients[("a", "s")] = {"files": self.spec}
        self.drop_request = True
        self.assertEqual((await self.toggle()).status_code, 503)
        await self.ws.remove_mcp("files", **self.scope)
        self.assertIs(self.state.clients[("a", "s")]["files"], self.spec)
        self.assertEqual(self.posts, [])

    async def test_explicit_add_retries_and_replaces_config(self) -> None:
        """An unpublished add reuses its ID only for the original config."""
        self.ws.default_mcps = []
        self.release.set()
        other = self.spec.model_copy(
            update={"mcp_config": HttpMCPConfig(url="https://other.invalid")},
        )
        for replacement in (self.spec, other):
            change_config = replacement is other
            with self.subTest(change_config=change_config):
                self.drop_response = True
                with self.assertRaises(TimeoutError):
                    await self.ws.add_mcp(self.spec, **self.scope)
                await self.ws.add_mcp(replacement, **self.scope)
                client = self.state.clients[("a", "s")]["files"]
                self.assertEqual(
                    (
                        client.mcp_config,
                        self.registration_ids[-2] != self.registration_ids[-1],
                    ),
                    (replacement.mcp_config, change_config),
                )
                await self.ws.remove_mcp("files", **self.scope)

    async def test_same_id_with_different_payload_conflicts(self) -> None:
        """The idempotency key also binds the initial runtime headers."""
        self.release.set()
        self.drop_response = True
        await self.toggle()
        original = self.state.clients[("a", "s")]["files"]
        response = await self.gateway.post(
            "/mcps",
            params={**self.scope, "registration_id": self.registration_ids[0]},
            json={
                **self.spec.model_dump(mode="json"),
                "runtime_headers": {"X-Tenant": "other"},
            },
        )
        self.assertEqual(response.status_code, 409)
        self.assertIs(self.state.clients[("a", "s")]["files"], original)

    async def test_gateway_ignoring_registration_id_keeps_conflicts(
        self,
    ) -> None:
        """Older gateways accept an ordinary POST and reject its replay."""
        self.release.set()
        self.drop_response = True
        backend = self.ws._gateway.backend
        relay = backend.exec_shell

        async def legacy_relay(
            argv: list[str],
            **kwargs: object,
        ) -> SimpleNamespace:
            argv = argv.copy()
            argv[4] = str(
                httpx.URL(argv[4]).copy_remove_param("registration_id"),
            )
            return await relay(argv, **kwargs)

        with patch.object(backend, "exec_shell", legacy_relay):
            first = await self.toggle()
            original = self.state.clients[("a", "s")]["files"]
            retry = await self.toggle()
        self.assertEqual(
            (first.status_code, retry.status_code, self.posts),
            (503, 503, [200, 409]),
        )
        self.assertIs(self.state.clients[("a", "s")]["files"], original)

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
