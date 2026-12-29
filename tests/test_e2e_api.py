# -*- coding: utf-8 -*-
"""Test per-scope MCP isolation through the HTTP API and real Redis."""
import os
import tempfile
from unittest import IsolatedAsyncioTestCase, SkipTest
from uuid import uuid4

import httpx
import redis
from http_server_test_support import serve_http
from redis.backoff import NoBackoff
from redis.retry import Retry

from agentscope.app import create_app
from agentscope.app.message_bus import RedisMessageBus
from agentscope.app.storage import RedisStorage
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.mcp import MCPClient, HttpMCPConfig


class TestPerAgentMCPAPI(IsolatedAsyncioTestCase):
    """Per-agent MCP isolation via full HTTP API stack."""

    port: int

    @classmethod
    def setUpClass(cls) -> None:
        """Probe Redis once and skip only when the default is unavailable."""
        cls.port = int(os.environ.get("AGENTSCOPE_TEST_REDIS_PORT", "6379"))
        with redis.Redis(
            host="127.0.0.1",
            port=cls.port,
            socket_connect_timeout=1,
            socket_timeout=1,
            retry=Retry(NoBackoff(), 0),
        ) as client:
            try:
                client.ping()
            except (redis.ConnectionError, redis.TimeoutError) as exc:
                if "AGENTSCOPE_TEST_REDIS_PORT" in os.environ:
                    raise
                raise SkipTest("Local Redis is unavailable") from exc

    async def asyncSetUp(self) -> None:
        """Scope the server, workspaces and HTTP connections to one test."""
        # pylint: disable-next=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        app = create_app(
            storage=RedisStorage(host="127.0.0.1", port=self.port),
            message_bus=RedisMessageBus(host="127.0.0.1", port=self.port),
            workspace_manager=LocalWorkspaceManager(
                basedir=workdir,
                default_mcps=[
                    MCPClient(
                        name="default-search",
                        is_stateful=False,
                        mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
                    ),
                ],
            ),
        )
        url = await self.enterAsyncContext(serve_http(app))
        self.client = await self.enterAsyncContext(
            httpx.AsyncClient(
                base_url=url,
                headers={"X-User-ID": uuid4().hex},
                timeout=30.0,
                trust_env=False,
            ),
        )
        self.addAsyncCleanup(self._clear_mcp_library)

    async def _clear_mcp_library(self) -> None:
        """Workspace registrations also persist in this test user's library."""
        library = await self.client.get("/mcp")
        self.assertEqual(library.status_code, 200, library.text)
        for record in library.json():
            response = await self.client.delete(f"/mcp/{record['id']}")
            self.assertEqual(response.status_code, 204, response.text)

    async def _delete_agent(self, agent_id: str) -> None:
        """Deleting the agent also removes its sessions."""
        response = await self.client.delete(f"/agent/{agent_id}")
        self.assertEqual(response.status_code, 204, response.text)

    async def _create_agent(self, name: str) -> str:
        resp = await self.client.post(
            "/agent/",
            json={"name": name, "system_prompt": "You are helpful."},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        agent_id = resp.json()["agent_id"]
        self.addAsyncCleanup(self._delete_agent, agent_id)
        return agent_id

    async def _create_session(self, agent_id: str) -> str:
        resp = await self.client.post(
            "/sessions/",
            json={"agent_id": agent_id},
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        return resp.json()["session_id"]

    async def _list_mcps(
        self,
        agent_id: str,
        session_id: str,
    ) -> list[str]:
        resp = await self.client.get(
            "/workspace/mcp",
            params={"agent_id": agent_id, "session_id": session_id},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        return [m["name"] for m in resp.json()]

    async def test_add_mcp_per_agent_isolation(self) -> None:
        """Both agents get the default MCP. Only the leader gets the extra."""
        leader = await self._create_agent("LeaderAdd")
        worker = await self._create_agent("WorkerAdd")
        lsid = await self._create_session(leader)
        wsid = await self._create_session(worker)

        self.assertEqual(
            await self._list_mcps(leader, lsid),
            ["default-search"],
        )
        self.assertEqual(
            await self._list_mcps(worker, wsid),
            ["default-search"],
        )

        resp = await self.client.post(
            "/workspace/mcp",
            json=MCPClient(
                name="leader-extra",
                is_stateful=False,
                mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
            ).model_dump(),
            params={"agent_id": leader, "session_id": lsid},
        )
        self.assertEqual(resp.status_code, 201, resp.text)

        l_names = await self._list_mcps(leader, lsid)
        self.assertIn("leader-extra", l_names)
        w_names = await self._list_mcps(worker, wsid)
        self.assertNotIn("leader-extra", w_names)

    async def test_duplicate_mcp_returns_409(self) -> None:
        """The same name within one scope returns 409."""
        leader = await self._create_agent("LeaderDup")
        lsid = await self._create_session(leader)

        mcp = MCPClient(
            name="dup-me",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
        )
        resp = await self.client.post(
            "/workspace/mcp",
            json=mcp.model_dump(),
            params={"agent_id": leader, "session_id": lsid},
        )
        self.assertEqual(resp.status_code, 201, resp.text)

        resp = await self.client.post(
            "/workspace/mcp",
            json=mcp.model_dump(),
            params={"agent_id": leader, "session_id": lsid},
        )
        self.assertEqual(resp.status_code, 409, resp.text)
        self.assertIn("already exists", resp.json()["detail"].lower())

    async def test_remove_mcp_per_agent_isolation(self) -> None:
        """Remove from the leader; the worker is unaffected."""
        leader = await self._create_agent("LeaderRm")
        worker = await self._create_agent("WorkerRm")
        lsid = await self._create_session(leader)
        wsid = await self._create_session(worker)

        mcp = MCPClient(
            name="to-remove",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
        )
        for agent_id, session_id in ((leader, lsid), (worker, wsid)):
            resp = await self.client.post(
                "/workspace/mcp",
                json=mcp.model_dump(),
                params={"agent_id": agent_id, "session_id": session_id},
            )
            self.assertEqual(resp.status_code, 201, resp.text)

        resp = await self.client.delete(
            "/workspace/mcp/to-remove",
            params={"agent_id": leader, "session_id": lsid},
        )
        self.assertEqual(resp.status_code, 204, resp.text)

        remaining = await self._list_mcps(leader, lsid)
        self.assertEqual(remaining, ["default-search"])
        self.assertCountEqual(
            await self._list_mcps(worker, wsid),
            ["default-search", "to-remove"],
        )

    async def test_mcp_isolated_between_sessions_of_one_agent(self) -> None:
        """Two sessions of one agent hold independent MCP sets."""
        agent = await self._create_agent("TwoSessions")
        sid_a = await self._create_session(agent)
        sid_b = await self._create_session(agent)

        resp = await self.client.post(
            "/workspace/mcp",
            json=MCPClient(
                name="session-a-only",
                is_stateful=False,
                mcp_config=HttpMCPConfig(url="http://127.0.0.1:1/mcp"),
            ).model_dump(),
            params={"agent_id": agent, "session_id": sid_a},
        )
        self.assertEqual(resp.status_code, 201, resp.text)

        a_names = await self._list_mcps(agent, sid_a)
        self.assertIn("session-a-only", a_names)
        b_names = await self._list_mcps(agent, sid_b)
        self.assertNotIn("session-a-only", b_names)
        self.assertIn("default-search", b_names)

        # Deleting session A drops its declaration: a session recreated
        # later starts from default_mcps again.
        deleted = await self.client.delete(
            f"/sessions/{sid_a}",
            params={"agent_id": agent},
        )
        self.assertEqual(deleted.status_code, 204, deleted.text)
        sid_c = await self._create_session(agent)
        c_names = await self._list_mcps(agent, sid_c)
        self.assertNotIn("session-a-only", c_names)
        self.assertIn("default-search", c_names)
