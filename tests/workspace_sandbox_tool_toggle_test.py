# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Exercise sandbox tool toggles through the host and gateway routes."""
import asyncio
import json
import os
import tempfile
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi import FastAPI
from mcp.types import Tool, ToolAnnotations

from agentscope.app._router import _workspace as routes
from agentscope.app._service import WorkspaceService
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.mcp._config import MCPToolSummary
from agentscope.tool import LocalBackend, ToolChunk
from agentscope.workspace import DockerWorkspace
from agentscope.workspace._base import (
    MCPConcurrentMutationError,
    MCPPersistenceError,
)
from agentscope.workspace._gateway_client import GatewayClient
from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _build_app,
    _State,
)


class _SandboxGatewayTestCase(IsolatedAsyncioTestCase):
    """Connect a workspace to the in-process gateway and management API."""

    async def asyncSetUp(self) -> None:
        spec = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://files.invalid"),
        )
        self.workspace = DockerWorkspace(default_mcps=[spec])
        gateway = GatewayClient(Mock(), 5600)
        self.workspace._gateway = gateway
        self.addAsyncCleanup(self.workspace.close)
        self.enterContext(
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                AsyncMock(return_value=[Tool(name="read", inputSchema={})]),
            ),
        )
        self.gateway_state = _State()
        self.remote = await self.enterAsyncContext(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=_build_app(self.gateway_state),
                ),
                base_url="http://gateway",
            ),
        )
        self.calls: list[tuple[str, str]] = []

        async def relay(
            method: str,
            path: str,
            *,
            params: dict[str, str],
            body: dict | None = None,
        ) -> tuple[int, bytes]:
            self.calls.append((method, path))
            result = await self.remote.request(
                method,
                path,
                params=params,
                json=body,
            )
            return result.status_code, result.content

        self.enterContext(patch.object(gateway, "exec_request", relay))
        app = FastAPI()
        app.include_router(routes.workspace_router)
        service = WorkspaceService(
            AsyncMock(),
            Mock(get_workspace=AsyncMock(return_value=self.workspace)),
            "secret",
        )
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
        self.scope = {"agent_id": "agent", "session_id": "session"}

    async def toggle(self, name: str) -> httpx.Response:
        """Disable the requested MCP's read tool in the current session."""
        return await self.host.patch(
            f"/workspace/mcp/{name}/tools",
            params=self.scope,
            json={"tool_name": "read", "enabled": False},
        )


class _HeldLock:
    """Stand-in for a transport lock that another task keeps held.

    A route that must not wait for the lock fails the moment it tries to
    take it, so the test needs no wall-clock budget to tell "bypassed the
    lock" from "blocked on it".
    """

    async def __aenter__(self) -> None:
        """Reject every acquisition: a held lock is never granted."""
        raise AssertionError("route waited for the transport lock")

    async def __aexit__(self, *exc_info: object) -> None:
        """Release nothing; entering always raises first."""


class SandboxToolToggleTest(_SandboxGatewayTestCase):
    """Only loading the session's list may register a cold sandbox MCP."""

    async def test_cold_patch_then_refresh_and_retry(self) -> None:
        """A cold PATCH has no gateway traffic; GET makes a retry possible."""
        missing = await self.toggle("missing")
        cold = await self.toggle("files")
        self.assertEqual(
            (missing.status_code, cold.status_code, self.calls),
            (404, 503, []),
        )
        self.assertIn("Refresh the MCP list and retry.", cold.json()["detail"])

        params = {**self.scope, "include_disabled": "true"}
        listed = await self.host.get("/workspace/mcp", params=params)
        self.assertEqual(
            (listed.status_code, listed.json()[0]["tools"][0]["enabled"]),
            (200, True),
        )
        self.assertEqual(self.calls.count(("POST", "/mcps")), 1)
        self.calls.clear()
        retry = await self.toggle("files")
        self.assertEqual(
            (retry.status_code, self.calls),
            (204, [("GET", "/mcps/files/tool-catalog")]),
        )
        updated = await self.host.get("/workspace/mcp", params=params)
        self.assertFalse(updated.json()[0]["tools"][0]["enabled"])

    async def test_reconcile_timed_out_registration(self) -> None:
        """Retry and remove work even when the first POST arrives last."""
        for action in ("retry", "remove"):
            for late in (False, True):
                with self.subTest(action=action, late=late):
                    await self._check_registration_timeout(action, late)

    async def _check_registration_timeout(
        self,
        action: str,
        late: bool,
    ) -> None:
        self.workspace.default_mcps[0].mcp_config.timeout = None
        gateway = self.workspace._gateway
        relay = gateway.exec_request
        scope = {**self.scope, "session_id": f"{action}-{late}"}
        release = asyncio.Event()
        if not late:
            release.set()
        sent = []

        async def delayed(*args: Any, **kwargs: Any) -> tuple:
            await release.wait()
            return await relay(*args, **kwargs)

        async def lose_reply(*args: Any, **kwargs: Any) -> tuple:
            sent.append(
                asyncio.create_task(delayed(*args, **kwargs)),
            )
            await asyncio.Event().wait()
            return await sent[0]

        with patch.object(gateway, "exec_request", lose_reply):
            with self.assertRaises(TimeoutError):
                await self.workspace.get_mcp_client(
                    "files",
                    **scope,
                    fallback_timeout=0.05,
                )
        (original,) = sent
        try:
            if not late:
                self.assertEqual((await original)[0], 200)
            if action == "retry":
                (client,) = await self.workspace.list_mcps(**scope)
                self.assertTrue(client.is_connected)
            # A delayed POST must stay retired after removal.
            await self.workspace.remove_mcp("files", **scope)
        finally:
            release.set()
            status, _ = await original
        registered = await self.remote.get("/mcps", params=scope)
        self.assertEqual(
            (
                status,
                registered.json(),
                self.workspace.list_mcp_specs(**scope),
            ),
            (410 if late else 200, [], []),
        )
        await self.workspace.add_mcp(
            self.workspace.default_mcps[0],
            **scope,
        )
        self.assertEqual(
            len(await self.workspace.list_mcps(**scope)),
            1,
        )

    async def test_registration_conflict_keeps_other_client(self) -> None:
        """A new attempt cannot adopt or remove an unrelated registration."""
        spec = self.workspace.default_mcps[0]
        registered = await self.remote.post(
            "/mcps",
            params=self.scope,
            json=spec.model_dump(mode="json"),
        )
        with self.assertRaisesRegex(RuntimeError, "409"):
            await self.workspace.get_mcp_client(spec.name, **self.scope)
        await self.workspace.remove_mcp(spec.name, **self.scope)
        remaining = await self.remote.get("/mcps", params=self.scope)
        self.assertEqual(
            (registered.status_code, [m["name"] for m in remaining.json()]),
            (200, [spec.name]),
        )

    async def test_eviction_reclaims_unacknowledged_registration(self) -> None:
        """An uncertain stateful transport still occupies a capacity slot."""
        spec = self.workspace.default_mcps[0]
        spec.is_stateful = True
        self.workspace.max_live_stateful_mcps = 1
        gateway = self.workspace._gateway
        relay = gateway.exec_request

        async def lose_response(*args: Any, **kwargs: Any) -> tuple:
            await relay(*args, **kwargs)
            raise OSError("Lost registration response")

        with patch.object(MCPClient, "connect", AsyncMock()):
            with patch.object(gateway, "exec_request", lose_response):
                with self.assertRaisesRegex(OSError, "Lost registration"):
                    await self.workspace.get_mcp_client("files", **self.scope)
            other = {**self.scope, "session_id": "other"}
            await self.workspace.get_mcp_client("files", **other)
        before = await self.remote.get("/mcps", params=self.scope)
        after = await self.remote.get("/mcps", params=other)
        self.assertEqual(
            (before.json(), [m["name"] for m in after.json()]),
            ([], ["files"]),
        )

    async def test_refresh_after_lost_eviction_response(self) -> None:
        """The evicted session can recover without a retry from its peer."""
        await self._check_interrupted_eviction(delete_late=False)

    async def test_delayed_eviction_spares_replacement(self) -> None:
        """A late DELETE cannot remove the replacement registration."""
        await self._check_interrupted_eviction(delete_late=True)

    async def _check_interrupted_eviction(self, delete_late: bool) -> None:
        spec = self.workspace.default_mcps[0]
        spec.is_stateful = True
        spec.mcp_config.timeout = None
        self.workspace.max_live_stateful_mcps = 1
        gateway = self.workspace._gateway
        relay = gateway.exec_request
        other = {**self.scope, "session_id": "other"}
        with patch.object(MCPClient, "connect", AsyncMock()):
            (original,) = await self.workspace.list_mcps(**self.scope)
            old_tool = await original.get_tool("read")

            async def lost(method: str, path: str, **kwargs: Any) -> tuple:
                self.assertEqual(method, "DELETE")
                if not delete_late:
                    status, _ = await relay(method, path, **kwargs)
                    self.assertEqual(status, 200)
                return await asyncio.Future()

            with patch.object(
                gateway,
                "exec_request",
                side_effect=lost,
            ) as lost_mock:
                with self.assertRaises(TimeoutError):
                    await self.workspace.get_mcp_client(
                        "files",
                        **other,
                        fallback_timeout=0.05,
                    )
            lost_mock.assert_awaited_once()
            deletion = lost_mock.await_args
            self.assertEqual(
                (original.is_connected, original.registration_pending),
                (False, True),
            )
            with self.assertRaisesRegex(RuntimeError, "registration"):
                await old_tool()
            if delete_late:
                # A peer must reclaim the uncertain slot before registering.
                with patch.object(
                    gateway,
                    "exec_request",
                    return_value=(503, b"busy"),
                ) as retry:
                    with self.assertRaisesRegex(RuntimeError, "503"):
                        await self.workspace.get_mcp_client("files", **other)
                    retry.assert_awaited_once_with(
                        *deletion.args,
                        **deletion.kwargs,
                    )

            params = {**self.scope, "include_disabled": True}
            refreshed = await self.host.get("/workspace/mcp", params=params)
            if delete_late:
                status, _ = await relay(*deletion.args, **deletion.kwargs)
                self.assertEqual(status, 200)
            again = await self.host.get("/workspace/mcp", params=params)
            for response in (refreshed, again):
                (row,) = response.json()
                names = [tool["raw_name"] for tool in row["tools"]]
                self.assertEqual((row["is_healthy"], names), (True, ["read"]))
            with self.assertRaisesRegex(RuntimeError, "registration"):
                await old_tool()
            peer = await self.remote.get("/mcps", params=other)
            posts = self.calls.count(("POST", "/mcps"))
            self.assertEqual((peer.json(), posts), ([], 2))

    async def test_remove_unacknowledged_explicit_add(self) -> None:
        """Removal can clean up an add that never committed a declaration."""
        extra = self.workspace.default_mcps[0].copy_for_session()
        extra.name = "extra"
        gateway = self.workspace._gateway
        relay = gateway.exec_request

        async def lose_response(*args: Any, **kwargs: Any) -> tuple:
            await relay(*args, **kwargs)
            raise OSError("Lost registration response")

        with patch.object(gateway, "exec_request", lose_response):
            with self.assertRaisesRegex(OSError, "Lost registration"):
                await self.workspace.add_mcp(extra, **self.scope)
        await self.workspace.remove_mcp("extra", **self.scope)
        remote = await self.remote.get("/mcps", params=self.scope)
        specs = self.workspace.list_mcp_specs(**self.scope)
        self.assertEqual(
            (remote.json(), [m.name for m in specs]),
            ([], ["files"]),
        )

    async def test_first_open_can_pause_while_lookup_is_locked(self) -> None:
        """Declarations and pause both bypass the transport lock."""
        with patch.object(self.workspace, "_mcp_lock", _HeldLock()):
            params = {
                **self.scope,
                "include_disabled": True,
                "declarations_only": True,
            }
            listed = await self.host.get("/workspace/mcp", params=params)
            paused = await self.host.patch(
                "/workspace/mcp/files",
                params=self.scope,
                json={"enabled": False},
            )
            after = await self.host.get("/workspace/mcp", params=params)
        (row,) = listed.json()
        self.assertEqual(
            (
                listed.status_code,
                row["name"],
                row["enabled"],
                row["is_healthy"],
                paused.status_code,
                after.json()[0]["enabled"],
                self.calls,
            ),
            (200, "files", True, None, 204, False, []),
        )

    async def test_remove_during_gateway_registration(self) -> None:
        """A late gateway POST cannot leave a removed name occupied."""
        entered, release = asyncio.Event(), asyncio.Event()

        async def discover(_client: MCPClient) -> list:
            entered.set()
            await asyncio.wait_for(release.wait(), 2)
            return []

        with patch.object(MCPClient, "list_raw_tools", discover):
            loading = asyncio.create_task(
                self.workspace.list_mcps(**self.scope),
            )
            await asyncio.wait_for(entered.wait(), 1)
            remove = asyncio.create_task(
                self.workspace.remove_mcp("files", **self.scope),
            )
            await asyncio.sleep(0)
            release.set()
            await remove
            self.assertEqual(
                [client.name for client in await loading],
                ["files"],
            )
            await self.workspace.add_mcp(
                self.workspace.default_mcps[0],
                **self.scope,
            )
            removed_path = self.calls[1][1]
            self.assertTrue(
                removed_path.startswith("/mcps/files/registrations/"),
            )
            self.assertEqual(
                self.calls,
                [
                    ("POST", "/mcps"),
                    ("DELETE", removed_path),
                    ("POST", "/mcps"),
                ],
            )

    async def test_pause_after_resume_during_gateway_handshake(self) -> None:
        """A pause commits before the management GET finishes registering."""
        route = "/workspace/mcp/files"
        for enabled in (False, True):
            response = await self.host.patch(
                route,
                params=self.scope,
                json={"enabled": enabled},
            )
            self.assertEqual(response.status_code, 204)
        entered, release = asyncio.Event(), asyncio.Event()
        register = self.workspace._connect_mcp

        async def slow_register(*args: Any) -> MCPClient:
            entered.set()
            await release.wait()
            return await register(*args)

        with patch.object(self.workspace, "_connect_mcp", slow_register):
            listing = asyncio.create_task(
                self.host.get(
                    "/workspace/mcp",
                    params={**self.scope, "include_disabled": "true"},
                ),
            )
            try:
                await asyncio.wait_for(entered.wait(), 2)
                paused = await asyncio.wait_for(
                    self.host.patch(
                        route,
                        params=self.scope,
                        json={"enabled": False},
                    ),
                    1,
                )
                self.assertEqual(paused.status_code, 204)
                self.assertFalse(listing.done())
            finally:
                release.set()
                result = await listing
        (row,) = result.json()
        self.assertEqual(
            (result.status_code, row["enabled"], row["tools"], row["error"]),
            (200, False, [], None),
        )
        self.assertEqual(self.calls, [("POST", "/mcps")])
        self.assertEqual(await self.workspace.list_mcps(**self.scope), [])

    async def test_server_pause_and_resume(self) -> None:
        """Cold and warm pauses suppress gateway discovery and dispatch."""
        route = "/workspace/mcp/files"
        management = {**self.scope, "include_disabled": "true"}
        missing = await self.host.patch(
            "/workspace/mcp/missing",
            params=self.scope,
            json={"enabled": False},
        )
        self.assertEqual(missing.status_code, 404)
        for warm in (False, True):
            if warm:
                (proxy,) = await self.workspace.list_mcps(**self.scope)
                (tool,) = await proxy.list_tools()
            self.calls.clear()
            paused = await self.host.patch(
                route,
                params=self.scope,
                json={"enabled": False},
            )
            listed = await self.host.get("/workspace/mcp", params=management)
            (row,) = listed.json()
            conflict = await self.toggle("files")
            active = await self.workspace.list_mcps(**self.scope)
            if warm:
                with self.assertRaisesRegex(RuntimeError, "is disabled"):
                    await tool()
                self.assertEqual(await proxy.list_tools(), [])
            self.assertEqual(
                (
                    paused.status_code,
                    row["name"],
                    row["enabled"],
                    row["tool_catalog_available"],
                    [(t["raw_name"], t["enabled"]) for t in row["tools"]],
                    row["error"],
                    conflict.status_code,
                    active,
                    self.calls,
                ),
                (
                    204,
                    "files",
                    False,
                    warm,
                    [("read", True)] if warm else [],
                    None,
                    409,
                    [],
                    [],
                ),
            )
            resumed = await self.host.patch(
                route,
                params=self.scope,
                json={"enabled": True},
            )
            self.assertEqual((resumed.status_code, self.calls), (204, []))
            listed = await self.host.get("/workspace/mcp", params=management)
            (row,) = listed.json()
            self.assertEqual(
                (row["enabled"], [t["raw_name"] for t in row["tools"]]),
                (True, ["read"]),
            )

    async def test_empty_catalog_and_replacement(self) -> None:
        """An empty discovery belongs only to the original registration."""
        route = "/workspace/mcp/files"
        management = {**self.scope, "include_disabled": "true"}
        with patch.object(MCPClient, "list_all_raw_tools", return_value=[]):
            response = await self.host.get(
                "/workspace/mcp",
                params=management,
            )
            self.assertEqual(response.json()[0]["tools"], [])
        await self.host.patch(
            route,
            params=self.scope,
            json={"enabled": False},
        )

        async def snapshot(scope: dict) -> tuple:
            response = await self.host.get(
                "/workspace/mcp",
                params={**scope, "include_disabled": "true"},
            )
            (row,) = response.json()
            return row["tool_catalog_available"], row["tools"]

        other = {**self.scope, "session_id": "other"}
        self.calls.clear()
        await self.host.patch(route, params=other, json={"enabled": False})
        self.assertEqual(await snapshot(other), (False, []))
        self.assertEqual(await snapshot(self.scope), (True, []))
        self.assertEqual(self.calls, [])
        await self.workspace.remove_mcp("files", **self.scope)
        replacement = self.workspace.default_mcps[0].model_copy(
            update={"enabled": False},
        )
        await self.workspace.add_mcp(replacement, **self.scope)
        self.assertEqual(await snapshot(self.scope), (False, []))

    async def test_held_session_is_refused_once_purged(self) -> None:
        """A cleared session registers nothing on the gateway."""
        late = MCPClient(
            name="late",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://late.invalid"),
        )
        with self.workspace.hold_mcp_session(**self.scope):
            await self.workspace.purge_session(**self.scope)
            for operation in (
                self.workspace.add_mcp(late, **self.scope),
                self.workspace.remove_mcp("files", **self.scope),
            ):
                with self.assertRaises(MCPConcurrentMutationError):
                    await operation
        self.assertEqual((self.calls, self.workspace._mcp_specs), ([], {}))

    async def test_remove_after_cold_patch(self) -> None:
        """Removing a cold declaration sends no requests to the gateway."""
        cold = await self.toggle("files")
        removed = await self.host.delete(
            "/workspace/mcp/files",
            params=self.scope,
        )
        missing = await self.toggle("files")
        self.assertEqual(
            (
                cold.status_code,
                removed.status_code,
                missing.status_code,
                self.calls,
            ),
            (503, 204, 404, []),
        )

    async def test_evicted_proxy_requires_refresh(self) -> None:
        """An evicted session cannot toggle the other session's live MCP."""
        self.workspace.default_mcps[0].is_stateful = True
        self.workspace.max_live_stateful_mcps = 1
        with patch.object(MCPClient, "connect", AsyncMock()):
            await self.host.get("/workspace/mcp", params=self.scope)
            (proxy,) = await self.workspace.list_mcps(**self.scope)
            registration_id = proxy._registration_id
            other = {**self.scope, "session_id": "other"}
            with patch.object(
                type(proxy),
                "close",
                AsyncMock(side_effect=RuntimeError("Gateway busy")),
            ):
                with self.assertRaisesRegex(RuntimeError, "Gateway busy"):
                    await self.workspace.get_mcp_client("files", **other)
                self.assertEqual(self.calls.count(("POST", "/mcps")), 1)
                self.assertIs(
                    await self.workspace.get_mcp_client("files", **self.scope),
                    proxy,
                )
            await self.host.get(
                "/workspace/mcp",
                params=other,
            )
        self.assertIn(
            ("DELETE", f"/mcps/files/registrations/{registration_id}"),
            self.calls,
        )
        self.calls.clear()
        response = await self.toggle("files")
        self.assertEqual((response.status_code, self.calls), (503, []))

    async def test_evicted_tool_cannot_dispatch_after_reconnection(
        self,
    ) -> None:
        """Only the current registration's handles can dispatch on resume."""
        self.workspace.default_mcps[0].is_stateful = True
        self.workspace.max_live_stateful_mcps = 1
        with patch.object(MCPClient, "connect", AsyncMock()):
            (original,) = await self.workspace.list_mcps(**self.scope)
            old_tool = await original.get_tool("read")
            await self.workspace.list_mcps(agent_id="agent", session_id="peer")
            (current,) = await self.workspace.list_mcps(**self.scope)
            (tool,) = await current.list_tools()
        self.assertEqual(
            (original.is_connected, current.is_connected),
            (False, True),
        )

        entered, release = asyncio.Event(), asyncio.Event()

        async def dispatch(*_args: Any, **_kwargs: Any) -> tuple[int, bytes]:
            if not entered.is_set():
                entered.set()
                await release.wait()
            return 200, b'{"chunk":{"content":[],"state":"success"}}'

        with patch.object(
            self.workspace._gateway,
            "exec_request",
            side_effect=dispatch,
        ) as relay:
            running = asyncio.create_task(tool())
            try:
                await asyncio.wait_for(entered.wait(), 2)
                paused = await self.host.patch(
                    "/workspace/mcp/files",
                    params=self.scope,
                    json={"enabled": False},
                )
                self.assertEqual(paused.status_code, 204)
                with self.assertRaisesRegex(RuntimeError, "registration"):
                    await old_tool()
                with self.assertRaisesRegex(RuntimeError, "is disabled"):
                    await tool()
                self.assertEqual(relay.await_count, 1)
            finally:
                release.set()
                result = await running
            self.assertEqual(result.state, "success")
            await self.workspace.set_mcp_enabled("files", True, **self.scope)
            with self.assertRaisesRegex(RuntimeError, "registration"):
                await old_tool()
            self.assertEqual(
                ((await tool()).state, relay.await_count),
                ("success", 2),
            )

    async def test_delayed_path_call_spares_replacement(self) -> None:
        """A locally registered handle stays bound to its original server."""
        await self._check_delayed_call("read", listed=False)

    async def test_delayed_json_call_spares_replacement(self) -> None:
        """A listed legacy registration fences a tool named in the body."""
        await self._check_delayed_call("folder/read", listed=True)

    async def _check_delayed_call(self, name: str, listed: bool) -> None:
        gateway = self.workspace._gateway
        relay = gateway.exec_request
        spec = self.workspace.default_mcps[0].model_dump(mode="json")
        self.enterContext(
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                AsyncMock(return_value=[Tool(name=name, inputSchema={})]),
            ),
        )
        if listed:
            # Older callers can register without supplying an ID.
            await relay("POST", "/mcps", params=self.scope, body=spec)
            (client,) = await gateway.list_mcps(**self.scope)
        else:
            (client,) = await self.workspace.list_mcps(**self.scope)
        old_tool = await client.get_tool(name)
        spec["mcp_config"]["url"] = "https://replacement.invalid"

        async def replace_then_deliver(
            method: str,
            path: str,
            **kwargs: Any,
        ) -> tuple[int, bytes]:
            # Replace the MCP after the host check, before gateway lookup.
            await relay("DELETE", "/mcps/files", params=self.scope)
            status, _ = await relay(
                "POST",
                "/mcps",
                params=self.scope,
                body=spec,
            )
            self.assertEqual(status, 200)
            return await relay(method, path, **kwargs)

        dispatch = AsyncMock(
            return_value=ToolChunk(content=[], state="success"),
        )
        resolve = self.enterContext(
            patch.object(
                MCPClient,
                "get_tool",
                autospec=True,
                return_value=dispatch,
            ),
        )
        with patch.object(gateway, "exec_request", replace_then_deliver):
            stale = await old_tool(value="old")
        self.assertEqual(stale.state, "error")
        self.assertIn("HTTP 409", stale.content[0].text)
        resolve.assert_not_awaited()
        (current,) = await gateway.list_mcps(**self.scope)
        fresh = await current.get_tool(name)
        self.assertEqual((await fresh(value="new")).state, "success")
        dispatch.assert_awaited_once_with(value="new")
        server, tool = resolve.await_args.args
        self.assertEqual(
            (server.mcp_config.url, tool),
            ("https://replacement.invalid", name),
        )

    async def test_remove_queued_registration(self) -> None:
        """A cleared registration cannot start a delayed gateway POST."""
        self.workspace.max_live_stateful_mcps = 1
        self.workspace.default_mcps[0].is_stateful = True
        entered, release = asyncio.Event(), asyncio.Event()

        async def connect(_client: MCPClient) -> None:
            entered.set()
            await asyncio.wait_for(release.wait(), 3)

        with patch.object(MCPClient, "connect", connect):
            first = asyncio.create_task(
                self.workspace.get_mcp_client("files", session_id="first"),
            )
            await asyncio.wait_for(entered.wait(), 1)
            remove = asyncio.create_task(
                self.workspace.remove_mcp("files", session_id="second"),
            )
            queued = asyncio.create_task(
                self.workspace.list_mcps(session_id="second"),
            )
            extra = self.workspace.default_mcps[0].copy_for_session()
            extra.name = "extra"
            adding = asyncio.create_task(
                self.workspace.add_mcp(extra, session_id="third"),
            )
            await asyncio.sleep(0)
            purge = asyncio.create_task(
                self.workspace.purge_session(agent_id="", session_id="third"),
            )
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(asyncio.gather(first, remove, purge), 2)
            self.assertEqual(await queued, [])
            with self.assertRaisesRegex(RuntimeError, "session was cleared"):
                await adding
            self.assertEqual(self.calls, [("POST", "/mcps")])


class SandboxCatalogRegistrationTest(_SandboxGatewayTestCase):
    """Tool metadata must belong to the registration serving the call."""

    async def test_late_discovery_cannot_build_replacement_tool(self) -> None:
        """A delayed get_tool must not combine two registrations."""
        await self._check_late_catalog(full_catalog=False)

    async def test_late_full_catalog_cannot_replace_new_metadata(self) -> None:
        """A delayed management response must not overwrite the live cache."""
        await self._check_late_catalog(full_catalog=True)

    async def _check_late_catalog(self, full_catalog: bool) -> None:
        gateway = self.workspace._gateway
        relay = gateway.exec_request
        old = Tool(
            name="read",
            inputSchema={"type": "object", "properties": {"old": {}}},
            annotations=ToolAnnotations(readOnlyHint=True),
        )
        new = Tool(
            name="read",
            inputSchema={"type": "object", "properties": {"new": {}}},
            annotations=ToolAnnotations(readOnlyHint=False),
        )
        discover = AsyncMock(return_value=[old])
        self.enterContext(
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                discover,
            ),
        )
        (proxy,) = await self.workspace.list_mcps(**self.scope)
        (listed,) = await gateway.list_mcps(**self.scope)

        async def reconnect_before_delivery(
            method: str,
            path: str,
            **kwargs: Any,
        ) -> tuple[int, bytes]:
            old_response = await relay(method, path, **kwargs)
            self.assertEqual(old_response[0], 200)
            with patch.object(gateway, "exec_request", relay):
                await proxy.close(ignore_errors=False)
                discover.return_value = [new]
                await proxy.connect()
                self.assertEqual(await proxy.list_all_raw_tools(), [new])
            return old_response

        with patch.object(gateway, "exec_request", reconnect_before_delivery):
            with self.assertRaisesRegex(RuntimeError, "registration"):
                if full_catalog:
                    await proxy.list_all_raw_tools()
                else:
                    await proxy.get_tool("read")

        with self.assertRaisesRegex(RuntimeError, "409"):
            if full_catalog:
                await listed.list_all_raw_tools()
            else:
                await listed.list_raw_tools()
        handle = await proxy.get_tool("read")
        self.assertEqual(
            (handle.input_schema, handle.is_read_only),
            ({**new.input_schema, "required": []}, False),
        )

    async def test_stale_runtime_headers_cannot_leak_to_replacement(
        self,
    ) -> None:
        """A stale handle cannot push runtime headers onto a replacement."""
        gateway = self.workspace._gateway
        (proxy,) = await self.workspace.list_mcps(**self.scope)
        (listed,) = await gateway.list_mcps(**self.scope)
        await proxy.close(ignore_errors=False)
        await proxy.connect()

        with self.assertRaisesRegex(RuntimeError, "409"):
            await listed.set_runtime_headers(
                {"Authorization": "Bearer leaked"},
            )
        live = self.gateway_state.clients[
            (self.scope["agent_id"], self.scope["session_id"])
        ]["files"]
        self.assertEqual(live._runtime_headers, {})

    async def test_inflight_runtime_headers_cannot_overwrite_reconnect(
        self,
    ) -> None:
        """An in-flight header update must not stick after reconnect."""
        gateway = self.workspace._gateway
        relay = gateway.exec_request
        (proxy,) = await self.workspace.list_mcps(**self.scope)

        async def reconnect_before_delivery(
            method: str,
            path: str,
            **kwargs: Any,
        ) -> tuple[int, bytes]:
            old_response = await relay(method, path, **kwargs)
            self.assertEqual(old_response[0], 204)
            with patch.object(gateway, "exec_request", relay):
                await proxy.close(ignore_errors=False)
                await proxy.connect()
            return old_response

        with patch.object(gateway, "exec_request", reconnect_before_delivery):
            with self.assertRaisesRegex(RuntimeError, "registration"):
                await proxy.set_runtime_headers(
                    {"Authorization": "Bearer stale"},
                )

        self.assertEqual(proxy._runtime_headers, {})
        await proxy.close(ignore_errors=False)
        await proxy.connect()
        live = self.gateway_state.clients[
            (self.scope["agent_id"], self.scope["session_id"])
        ]["files"]
        self.assertEqual(live._runtime_headers, {})

    async def test_gateway_runtime_headers_route_checks_registration_id(
        self,
    ) -> None:
        """Direct gateway PUT rejects a mismatched registration_id."""
        (proxy,) = await self.workspace.list_mcps(**self.scope)
        stale_id = proxy._registration_id
        await proxy.close(ignore_errors=False)
        await proxy.connect()
        current_id = proxy._registration_id

        stale_res = await self.remote.put(
            "/mcps/files/runtime-headers",
            params={**self.scope, "registration_id": stale_id},
            json={"headers": {"Authorization": "Bearer leaked"}},
        )
        live = self.gateway_state.clients[
            (self.scope["agent_id"], self.scope["session_id"])
        ]["files"]
        self.assertEqual(
            (stale_res.status_code, live._runtime_headers),
            (409, {}),
        )

        ok_res = await self.remote.put(
            "/mcps/files/runtime-headers",
            params={**self.scope, "registration_id": current_id},
            json={"headers": {"Authorization": "Bearer fresh"}},
        )
        self.assertEqual(
            (ok_res.status_code, live._runtime_headers),
            (204, {"Authorization": "Bearer fresh"}),
        )


class SandboxCatalogConsistencyTest(_SandboxGatewayTestCase):
    """Filtered tool lists must not poison management catalogs or .mcp."""

    async def asyncSetUp(self) -> None:
        """Keep local storage alive until the sandbox workspace closes."""
        # pylint: disable-next=consider-using-with
        tmpdir = self.enterContext(tempfile.TemporaryDirectory())
        await super().asyncSetUp()
        self.workspace.host_workdir = tmpdir
        self.workspace.workdir = tmpdir
        self.workspace._backend = LocalBackend()

    async def test_filtered_agent_cache_does_not_poison_pause_catalog(
        self,
    ) -> None:
        """Pausing after agent discovery must not drop disabled tools."""
        ws = self.workspace
        ws.default_mcps[0].disable_tools = ["write"]
        discover = AsyncMock(
            return_value=[
                Tool(name="read", inputSchema={}),
                Tool(name="write", inputSchema={}),
            ],
        )
        self.enterContext(
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                discover,
            ),
        )
        (proxy,) = await ws.list_mcps(**self.scope)
        agent_tools = await proxy.list_tools()
        self.assertEqual(
            [t.name for t in agent_tools],
            ["mcp__files__read"],
        )
        self.assertIsNone(proxy.cached_tool_summaries())

        paused = await self.host.patch(
            "/workspace/mcp/files",
            params=self.scope,
            json={"enabled": False},
        )
        self.assertEqual(paused.status_code, 204)
        self.assertIsNone(ws.get_mcp_catalog("files", **self.scope))

        mcp_path = os.path.join(ws.workdir, ".mcp")
        with open(mcp_path, encoding="utf-8") as fh:
            persisted = json.load(fh)
        entry = persisted["mcps"][self.scope["agent_id"]][
            self.scope["session_id"]
        ][0]
        self.assertNotIn("last_tool_catalog", entry)

        management = {**self.scope, "include_disabled": "true"}
        listed_paused = await self.host.get(
            "/workspace/mcp",
            params=management,
        )
        (row,) = listed_paused.json()
        self.assertEqual(
            (row["tool_catalog_available"], row["tools"]),
            (False, []),
        )

        # Management discovery preserves both enabled and disabled.
        resumed = await self.host.patch(
            "/workspace/mcp/files",
            params=self.scope,
            json={"enabled": True},
        )
        self.assertEqual(resumed.status_code, 204)
        full_list = await self.host.get("/workspace/mcp", params=management)
        (full_row,) = full_list.json()
        self.assertEqual(
            [(t["raw_name"], t["enabled"]) for t in full_row["tools"]],
            [("read", True), ("write", False)],
        )

        re_paused = await self.host.patch(
            "/workspace/mcp/files",
            params=self.scope,
            json={"enabled": False},
        )
        self.assertEqual(re_paused.status_code, 204)
        after = await self.host.get("/workspace/mcp", params=management)
        (after_row,) = after.json()
        self.assertEqual(
            (
                after_row["tool_catalog_available"],
                [(t["raw_name"], t["enabled"]) for t in after_row["tools"]],
            ),
            (True, [("read", True), ("write", False)]),
        )

    async def test_empty_filters_preserve_only_complete_catalogs(self) -> None:
        """An empty denylist allows all tools, an empty allowlist none."""
        ws = self.workspace
        read = MCPToolSummary(
            name="mcp__files__read",
            raw_name="read",
            description="",
        )
        for session, allowed, denied, expected in (
            ("no_filter", None, None, [read]),
            ("empty_deny", None, [], [read]),
            ("empty_allow", [], None, None),
        ):
            with self.subTest(allowed=allowed, denied=denied):
                scope = {**self.scope, "session_id": session}
                spec = ws.default_mcps[0]
                spec.enable_tools = allowed
                spec.disable_tools = denied
                (proxy,) = await ws.list_mcps(**scope)
                await proxy.list_tools()
                await ws.set_mcp_enabled("files", False, **scope)
                await ws._restore_mcp_specs()
                saved = ws.get_mcp_catalog("files", **scope)
                self.assertEqual(saved, expected)

    async def test_legacy_gateway_fallback_does_not_poison_catalog(
        self,
    ) -> None:
        """A legacy /tools response can ignore include_disabled on pause."""
        ws = self.workspace
        ws.default_mcps[0].disable_tools = ["write"]
        (proxy,) = await ws.list_mcps(**self.scope)
        await ws.set_mcp_tool_enabled("files", "write", True, **self.scope)
        legacy = Mock(spec=["list_raw_tools"])
        legacy._runtime_headers_generation = 0
        legacy.list_raw_tools = AsyncMock(
            return_value=[Tool(name="read", inputSchema={})],
        )
        key = (self.scope["agent_id"], self.scope["session_id"])
        management = {**self.scope, "include_disabled": "true"}
        with patch.dict(self.gateway_state.clients[key], files=legacy):
            res = await self.host.get("/workspace/mcp", params=management)
            (row,) = res.json()
            self.assertEqual(
                (
                    res.status_code,
                    row["tool_catalog_read_only"],
                    [t["raw_name"] for t in row["tools"]],
                    ws.get_mcp_catalog("files", **self.scope),
                ),
                (200, True, ["read"], None),
            )
            with self.assertRaisesRegex(ValueError, "not found"):
                await proxy.get_tool("write")
            legacy.list_raw_tools.assert_awaited_once_with()
            await ws.set_mcp_enabled("files", False, **self.scope)
            await ws._restore_mcp_specs()
            paused = await self.host.get("/workspace/mcp", params=management)
            (row,) = paused.json()
            self.assertEqual(
                (row["tool_catalog_available"], row["tools"]),
                (False, []),
            )

            # A previously remembered full catalog must not be overwritten.
            await ws.set_mcp_enabled("files", True, **self.scope)
            full = proxy.summarize_tools(
                [Tool(name=n, inputSchema={}) for n in ("read", "write")],
            )
            await ws.remember_mcp_catalog(proxy, full, **self.scope)
            await self.host.get("/workspace/mcp", params=management)
            await ws.set_mcp_enabled("files", False, **self.scope)
            await ws._restore_mcp_specs()
            self.assertEqual(ws.get_mcp_catalog("files", **self.scope), full)

    async def test_pause_persistence_failure_does_not_mutate_catalogs(
        self,
    ) -> None:
        """A failing .mcp write during pause keeps _mcp_catalogs clean."""
        ws = self.workspace
        ws.default_mcps[0].disable_tools = ["write"]
        (proxy,) = await ws.list_mcps(**self.scope)
        await proxy.list_all_raw_tools()
        self.assertIsNotNone(proxy.cached_tool_summaries())
        self.assertIsNone(ws.get_mcp_catalog("files", **self.scope))

        backend = ws.get_backend()
        with patch.object(
            backend,
            "write_file_atomic",
            AsyncMock(side_effect=OSError("disk full")),
        ):
            with self.assertRaises(MCPPersistenceError):
                await ws.set_mcp_enabled(
                    "files",
                    False,
                    **self.scope,
                )

        self.assertIsNone(ws.get_mcp_catalog("files", **self.scope))
        self.assertEqual(ws._mcp_catalogs, {})
        self.assertTrue(proxy.enabled)


class SandboxClosedProxyReconnectTest(_SandboxGatewayTestCase):
    """Closed gateway proxies must reject cached lookups and reconnect."""

    async def _assert_refresh_required(self, proxy: MCPClient) -> None:
        """Reject a closed proxy without contacting the gateway."""
        key = (self.scope["agent_id"], self.scope["session_id"])
        self.assertIs(self.workspace._mcp_instances[key]["files"], proxy)
        self.assertEqual(
            (proxy.is_connected, proxy.registration_pending),
            (False, False),
        )

        self.calls.clear()
        message = "Refresh the MCP list and retry."
        cold = await self.toggle("files")
        with self.assertRaisesRegex(RuntimeError, message):
            await self.workspace.get_mcp_client(
                "files",
                **self.scope,
                connect_if_missing=False,
            )
        self.assertEqual((cold.status_code, self.calls), (503, []))
        self.assertIn(message, cold.json()["detail"])

    async def test_closed_stateless_proxy_requires_refresh_and_reconnects(
        self,
    ) -> None:
        """Refresh restores headers but never revives old tool handles."""
        (proxy,) = await self.workspace.list_mcps(**self.scope)
        self.assertTrue(proxy.is_connected)
        old_tool = await proxy.get_tool("read")
        headers = {"X-Token": "abc"}
        await proxy.set_runtime_headers(headers.copy())
        await proxy.close(ignore_errors=False)
        await self._assert_refresh_required(proxy)

        listed = await self.host.get(
            "/workspace/mcp",
            params={**self.scope, "include_disabled": "true"},
        )
        self.assertEqual(listed.status_code, 200)
        (row,) = listed.json()
        self.assertEqual((row["is_healthy"], row["error"]), (True, None))
        self.assertEqual([tool["raw_name"] for tool in row["tools"]], ["read"])
        self.assertTrue(proxy.is_connected)
        self.assertTrue(proxy.requires_connection)
        self.assertEqual(self.calls.count(("POST", "/mcps")), 1)
        key = (self.scope["agent_id"], self.scope["session_id"])
        live = self.gateway_state.clients[key]["files"]
        self.assertEqual(proxy._runtime_headers, headers)
        self.assertEqual(live._runtime_headers, headers)

        with self.assertRaisesRegex(RuntimeError, "registration"):
            await old_tool()
        self.assertEqual((await self.toggle("files")).status_code, 204)

    async def test_closed_stateless_proxy_reconnects_via_list_and_get_client(
        self,
    ) -> None:
        """Both workspace lookups re-register the same stateless proxy."""
        (proxy,) = await self.workspace.list_mcps(**self.scope)
        await proxy.close(ignore_errors=False)
        (listed,) = await self.workspace.list_mcps(**self.scope)
        self.assertIs(listed, proxy)
        self.assertTrue(proxy.is_connected)
        self.assertEqual(
            [tool.name for tool in await proxy.list_raw_tools()],
            ["read"],
        )

        await proxy.close(ignore_errors=False)
        client = await self.workspace.get_mcp_client("files", **self.scope)
        self.assertIs(client, proxy)
        self.assertTrue(proxy.is_connected)

    async def test_closed_stateful_proxy_requires_refresh_and_reconnects(
        self,
    ) -> None:
        """A closed stateful proxy also requires a list refresh."""
        self.workspace.default_mcps[0].is_stateful = True
        with patch.object(MCPClient, "connect", AsyncMock()):
            (proxy,) = await self.workspace.list_mcps(**self.scope)
            await proxy.close(ignore_errors=False)
            await self._assert_refresh_required(proxy)
            (listed,) = await self.workspace.list_mcps(**self.scope)
            self.assertIs(listed, proxy)
            self.assertTrue(proxy.is_connected)
