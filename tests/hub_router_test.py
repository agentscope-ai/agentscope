# -*- coding: utf-8 -*-
# pylint: disable=too-many-public-methods, protected-access
"""Hub router test case — browse and install, without any network."""
import asyncio
import io
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import quote
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch

import mcp.types as mcp_types
from fastapi.testclient import TestClient
from redis_test_support import fake_backends

from agentscope.app import create_app
from agentscope.app._router import _workspace as workspace_router
from agentscope.app._service import SessionService, WorkspaceService
from agentscope.app.hub import (
    MCPCard,
    MCPHubBase,
    MCPHubPage,
    SkillArchive,
    SkillCard,
    SkillHubBase,
    SkillHubPage,
)
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.mcp import MCPClient
from agentscope.mcp._utils import build_mcp_tool_name
from agentscope.workspace import LocalWorkspace
from agentscope.workspace._gateway_client import GatewayCatalogUnavailableError

HEADERS = {"X-User-ID": "alice"}

SKILL_MD = """---
name: gifgrep
description: Find GIFs.
---

# gifgrep
"""


def _zip_bytes(files: dict) -> bytes:
    """Build an in-memory ZIP from ``{name: text}``."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


class FakeMCPHub(MCPHubBase):
    """A three-card MCP hub: one public, one behind an API key, and one
    carrying the display metadata an install snapshots."""

    def __init__(self) -> None:
        """Register the fixture cards."""
        super().__init__("fake", "Fake MCP Hub", "For testing.")
        self.cards = {
            "tagged": MCPCard(
                hub_id="fake",
                name="tagged",
                display_name="Tagged",
                description="A card with metadata.",
                tags=["search", "docs"],
                auth="none",
                config_template={
                    "type": "http_mcp",
                    "url": "https://tagged.invalid/sse",
                },
            ),
            "echo": MCPCard(
                hub_id="fake",
                name="echo",
                auth="none",
                is_stateful=False,
                config_template={
                    "type": "http_mcp",
                    "url": "https://echo.invalid/sse",
                },
            ),
            "notion": MCPCard(
                hub_id="fake",
                name="notion",
                inputs_schema={
                    "type": "object",
                    "properties": {
                        "api_key": {
                            "type": "string",
                            "writeOnly": True,
                            "format": "password",
                        },
                    },
                    "required": ["api_key"],
                },
                config_template={
                    "type": "http_mcp",
                    "url": "https://notion.invalid/sse",
                    "headers": {"Authorization": "Bearer ${api_key}"},
                },
            ),
            "gitlab": MCPCard(
                hub_id="fake",
                name="gitlab",
                auth="inputs",
                is_stateful=True,
                inputs_schema={
                    "type": "object",
                    "properties": {
                        "api_key": {
                            "type": "string",
                            "writeOnly": True,
                            "format": "password",
                        },
                        "base_url": {
                            "type": "string",
                            "default": "https://gitlab.com/api/v4",
                        },
                    },
                    "required": ["api_key"],
                },
                config_template={
                    "type": "stdio_mcp",
                    "command": "uvx",
                    "args": ["gitlab-mcp"],
                    "env": {
                        "GITLAB_TOKEN": "${api_key}",
                        "GITLAB_API_URL": "${base_url}",
                    },
                },
            ),
        }
        # A card whose id is opaque and contains a slash, the shape
        # registries such as ``io.github.owner/name`` use. Its ``name``
        # stays a valid client name, so it can be installed.
        self.owner_scoped_card = MCPCard(
            hub_id="fake",
            id="io.github.upstash/context7",
            name="context7",
            auth="none",
            config_template={
                "type": "http_mcp",
                "url": "https://context7.invalid/sse",
            },
        )

    async def list_mcps(
        self,
        user_id: str,
        q: str | None = None,
        cursor: str | None = None,
        limit: int = 20,
    ) -> MCPHubPage:
        """Return the fixture cards, filtered by ``q``."""
        cards = [
            card for card in self.cards.values() if not q or q in card.name
        ]
        return MCPHubPage(cards=cards[:limit])

    async def get_mcp(self, user_id: str, card_id: str) -> MCPCard:
        """Return one fixture card."""
        if card_id == self.owner_scoped_card.id:
            return self.owner_scoped_card
        if card_id == "tagged/install":
            return self.owner_scoped_card.model_copy(update={"id": card_id})
        return self.cards[card_id]


class FakeSkillHub(SkillHubBase):
    """A one-card skill hub serving an in-memory archive."""

    def __init__(self) -> None:
        """Register the fixture card."""
        super().__init__("fakeskills", "Fake Skill Hub")
        self.card = SkillCard(
            hub_id="fakeskills",
            name="gifgrep",
            display_name="GIF Grep",
            description="Find GIFs.",
            tags=["media"],
            author="Len",
            icon_url="https://avatars.invalid/len",
            url="https://hub.invalid/skills/gifgrep",
            markdown=SKILL_MD,
        )
        self.owner_scoped_card = SkillCard(
            hub_id="fakeskills",
            id="runware/music",
            name="music",
            markdown=SKILL_MD,
        )
        self.download_users: list[str] = []

    async def list_skills(
        self,
        user_id: str,
        q: str | None = None,
        cursor: str | None = None,
        limit: int = 20,
    ) -> SkillHubPage:
        """Return the single fixture card."""
        return SkillHubPage(cards=[self.card], next_cursor="page-2")

    async def get_skill(self, user_id: str, card_id: str) -> SkillCard:
        """Return the fixture card, or raise for anything else."""
        if card_id == self.owner_scoped_card.id:
            return self.owner_scoped_card
        if card_id != "gifgrep":
            raise KeyError(card_id)
        return self.card

    async def download(
        self,
        user_id: str,
        card_id: str,
        version: str | None = None,
    ) -> SkillArchive:
        """Return the format and stream required by the hub contract."""
        self.download_users.append(user_id)
        return SkillArchive("zip", self._download_stream(card_id))

    async def _download_stream(
        self,
        card_id: str,
    ) -> AsyncIterator[bytes]:
        """Yield an in-memory ZIP, or raise for an unknown card."""
        if card_id == "nozip":
            yield b"not a zip at all"
            return
        if card_id == "nomd":
            yield _zip_bytes({"README.md": "nothing here"})
            return
        if card_id != "gifgrep":
            raise KeyError(card_id)
        yield _zip_bytes({"SKILL.md": SKILL_MD, "notes.md": "x"})


class _WorkspaceRouterTestCase(IsolatedAsyncioTestCase):
    """Provide a local workspace and an agent/session for route tests."""

    _client: TestClient
    _scope: dict[str, str]
    _workdir: str

    def _start_app(self, **options: Any) -> None:
        """Start a fresh app configured with the given create_app options."""
        # enterContext is the unittest-native way to bind a context
        # manager to the test's lifetime; pylint does not recognise it.
        # pylint: disable=consider-using-with
        workdir = self.enterContext(tempfile.TemporaryDirectory())
        self._workdir = workdir
        storage, bus = fake_backends(self)
        app = create_app(
            storage=storage,
            message_bus=bus,
            workspace_manager=LocalWorkspaceManager(workdir),
            enable_index_worker=False,
            **options,
        )
        self._client = self.enterContext(TestClient(app))
        self._scope = self._new_scope()

    def _new_scope(self) -> dict[str, str]:
        """Create an agent with one session."""
        agent_id = self._client.post(
            "/agent/",
            json={"name": "tester", "system_prompt": "hi"},
            headers=HEADERS,
        ).json()["agent_id"]
        session_id = self._client.post(
            "/sessions/",
            json={"agent_id": agent_id},
            headers=HEADERS,
        ).json()["session_id"]
        return {"agent_id": agent_id, "session_id": session_id}


class WorkspaceStdioAllowlistTest(_WorkspaceRouterTestCase):
    """Check the registration policy through the workspace endpoint."""

    def _register(self, config: dict[str, Any]) -> int:
        """Register a client and return the HTTP status code."""
        response = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            headers=HEADERS,
            json={
                "name": "probe",
                "is_stateful": config["type"] == "stdio_mcp",
                "mcp_config": config,
            },
        )
        return response.status_code

    def test_rejected_stdio_commands(self) -> None:
        """Refuse unlisted commands before adding or storing a client."""
        for allowed, commands in (
            ([], ["npx"]),
            (["npx"], ["cmd", "/tmp/bin/npx", "npx.exe", "NPX", "npx "]),
        ):
            self._start_app(allowed_stdio_commands=allowed)
            for command in commands:
                with self.subTest(allowed=allowed, command=command):
                    with patch.object(LocalWorkspace, "add_mcp") as add_mcp:
                        status = self._register(
                            {"type": "stdio_mcp", "command": command},
                        )
                    self.assertEqual(status, 403)
                    add_mcp.assert_not_called()
            records = self._client.get("/mcp", headers=HEADERS).json()
            self.assertEqual(records, [])

    def test_permitted_mcp_registration(self) -> None:
        """Register listed, unrestricted and HTTP clients in the library."""
        stdio = {"type": "stdio_mcp", "command": "npx"}
        http = {"type": "http_mcp", "url": "https://example.invalid/mcp"}
        cases: list[tuple[dict[str, list[str]], dict[str, str]]] = [
            ({"allowed_stdio_commands": ["npx"]}, stdio),
            ({}, stdio),
            ({"allowed_stdio_commands": []}, http),
        ]
        for options, config in cases:
            with self.subTest(options=options, config=config):
                self._start_app(**options)
                with patch.object(MCPClient, "connect"):
                    self.assertEqual(self._register(config), 201)
                records = self._client.get("/mcp", headers=HEADERS).json()
                self.assertEqual(
                    [record["name"] for record in records],
                    ["probe"],
                )

    def test_rejected_stdio_dangerous_env_vars(self) -> None:
        """Refuse loader/path env overrides even for allowlisted commands."""
        self._start_app(allowed_stdio_commands=["npx"])
        dangerous_envs = (
            {"PATH": "/tmp/evil:/usr/bin"},
            {"path": "/tmp/evil"},
            {"LD_PRELOAD": "/tmp/evil.so"},
            {"DYLD_INSERT_LIBRARIES": "/tmp/evil.dylib"},
            {"NODE_OPTIONS": "--require /tmp/evil.js"},
            {"PYTHONPATH": "/tmp/evil"},
            {"BASH_ENV": "/tmp/evil.sh"},
        )
        for env in dangerous_envs:
            with self.subTest(env=env):
                with patch.object(LocalWorkspace, "add_mcp") as add_mcp:
                    status = self._register(
                        {
                            "type": "stdio_mcp",
                            "command": "npx",
                            "env": env,
                        },
                    )
                self.assertEqual(status, 403)
                add_mcp.assert_not_called()
        records = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual(records, [])

    def test_permitted_stdio_benign_and_unrestricted_env(self) -> None:
        """Allow benign env vars under allowlist and any env when unset."""
        benign = {
            "type": "stdio_mcp",
            "command": "npx",
            "env": {"API_KEY": "secret", "NODE_ENV": "production"},
        }
        unrestricted_override = {
            "type": "stdio_mcp",
            "command": "npx",
            "env": {"PATH": "/custom/bin:/usr/bin"},
        }
        cases: list[tuple[dict[str, list[str]], dict[str, Any]]] = [
            ({"allowed_stdio_commands": ["npx"]}, benign),
            ({}, unrestricted_override),
        ]
        for options, config in cases:
            with self.subTest(options=options, config=config):
                self._start_app(**options)
                with patch.object(MCPClient, "connect"):
                    self.assertEqual(self._register(config), 201)


class HubRouterTest(_WorkspaceRouterTestCase):
    """Browse and install through the hub endpoints."""

    def setUp(self) -> None:
        """Start an app wired to the fake hubs and a local workspace."""
        self._skill_hub = FakeSkillHub()
        self._start_app(mcp_hubs=[FakeMCPHub()], skill_hubs=[self._skill_hub])

    # ── browse ────────────────────────────────────────────────────

    def test_lists_hubs(self) -> None:
        """Each kind lists only its own hubs."""
        mcp = self._client.get("/hub/mcp", headers=HEADERS).json()
        skill = self._client.get("/hub/skill", headers=HEADERS).json()

        self.assertEqual([h["hub_id"] for h in mcp], ["fake"])
        self.assertEqual([h["hub_id"] for h in skill], ["fakeskills"])
        self.assertEqual(mcp[0]["display_name"], "Fake MCP Hub")

    def test_browses_cards(self) -> None:
        """Cards come back with the inputs the user must fill."""
        body = self._client.get(
            "/hub/mcp/fake/cards",
            headers=HEADERS,
        ).json()

        names = [c["name"] for c in body["cards"]]
        self.assertEqual(sorted(names), ["echo", "gitlab", "notion", "tagged"])
        notion = next(c for c in body["cards"] if c["name"] == "notion")
        prop = notion["inputs_schema"]["properties"]["api_key"]
        self.assertTrue(prop["writeOnly"])

    def test_search_and_cursor_are_forwarded(self) -> None:
        """``q`` filters, and the hub's cursor reaches the caller."""
        filtered = self._client.get(
            "/hub/mcp/fake/cards",
            params={"q": "not"},
            headers=HEADERS,
        ).json()
        skills = self._client.get(
            "/hub/skill/fakeskills/cards",
            headers=HEADERS,
        ).json()

        self.assertEqual([c["name"] for c in filtered["cards"]], ["notion"])
        self.assertEqual(skills["next_cursor"], "page-2")

    def test_unknown_hub(self) -> None:
        """An unregistered hub id is a 404."""
        response = self._client.get("/hub/mcp/nope/cards", headers=HEADERS)

        self.assertEqual(response.status_code, 404)

    def test_unknown_card(self) -> None:
        """An unknown card id is a 404."""
        response = self._client.get(
            "/hub/skill/fakeskills/cards/missing",
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 404)

    def test_gets_owner_scoped_skill_card(self) -> None:
        """A slash in an opaque card id stays inside the path parameter."""
        card_id = quote("runware/music", safe="")

        response = self._client.get(
            f"/hub/skill/fakeskills/cards/{card_id}",
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["id"], "runware/music")

    def _assert_installed_card(
        self,
        body: dict[str, Any],
        card: MCPCard,
        name: str,
    ) -> None:
        """Check the generated record ID and the full installation view."""
        self.assertRegex(body["id"], r"\A[0-9a-f]{32}\Z")
        self.assertEqual(
            body,
            {
                "id": body["id"],
                "name": name,
                "is_stateful": card.is_stateful,
                "enabled": True,
                "display_name": card.display_name,
                "description": card.description,
                "tags": card.tags,
                "author": card.author,
                "icon_url": card.icon_url,
                "url": card.url,
                "hub_id": card.hub_id,
                "card_id": card.id,
                "version": card.version,
            },
        )

    def test_gets_owner_scoped_mcp_card(self) -> None:
        """A slash in an opaque MCP card id stays inside the parameter."""
        card = FakeMCPHub().owner_scoped_card
        card_id = quote(card.id, safe="")

        fetched = self._client.get(
            f"/hub/mcp/fake/cards/{card_id}",
            headers=HEADERS,
        )
        installed = self._install_mcp(card_id)

        self.assertEqual(fetched.status_code, 200)
        self.assertEqual(fetched.json(), card.model_dump(mode="json"))
        self.assertEqual(installed.status_code, 201)
        self._assert_installed_card(installed.json(), card, card.name)

    def test_gets_mcp_card_ending_in_install(self) -> None:
        """GET treats the action suffix as part of the card ID."""
        expected = FakeMCPHub().owner_scoped_card.model_dump(mode="json")
        expected["id"] = "tagged/install"
        response = self._client.get(
            "/hub/mcp/fake/cards/tagged/install",
            headers=HEADERS,
        )
        self.assertEqual(response.history, [])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)

    def test_mcp_trailing_slash_redirects(self) -> None:
        """Redirect literal trailing slashes without losing URL or body."""
        base = "/hub/mcp/fake/cards"
        hub = FakeMCPHub()
        tagged = hub.cards["tagged"]
        scoped = hub.owner_scoped_card
        encoded = quote(scoped.id, safe="")
        for method, suffix, card in (
            ("GET", "", tagged),
            ("GET", "/tagged", tagged),
            ("GET", f"/{encoded}", scoped),
            ("POST", "/tagged/install", tagged),
            ("POST", f"/{encoded}/install", scoped),
        ):
            with self.subTest(method=method, suffix=suffix):
                target = f"{base}{suffix}?q=tagged"
                name = f"custom-{card.name}"
                response = self._client.request(
                    method,
                    f"{base}{suffix}/?q=tagged",
                    headers=HEADERS,
                    json={"name": name} if method == "POST" else None,
                )
                self.assertEqual(
                    [
                        (item.status_code, item.headers["location"])
                        for item in response.history
                    ],
                    [(307, target)],
                )
                self.assertEqual(
                    response.request.url.raw_path.decode(),
                    target,
                )
                if method == "POST":
                    self.assertEqual(response.status_code, 201)
                    self._assert_installed_card(response.json(), card, name)
                else:
                    self.assertEqual(response.status_code, 200)
                    expected = card.model_dump(mode="json")
                    if not suffix:
                        expected = {"cards": [expected], "next_cursor": None}
                    self.assertEqual(response.json(), expected)

    def test_encoded_final_slash_belongs_to_mcp_id(self) -> None:
        """Do not resolve the unknown ID 'tagged/' to 'tagged'."""
        response = self._client.get(
            "/hub/mcp/fake/cards/tagged%2F",
            headers=HEADERS,
        )
        self.assertEqual(response.history, [])
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"detail": "Hub 'fake' has no MCP 'tagged/'."},
        )

    # ── install: MCP ──────────────────────────────────────────────

    def _install_mcp(self, card_id: str, **body: Any) -> Any:
        """POST an MCP install. Installing is user-level, so unlike the
        skill endpoint it takes no session scope."""
        return self._client.post(
            f"/hub/mcp/fake/cards/{card_id}/install",
            json=body,
            headers=HEADERS,
        )

    def test_install_rejects_missing_value(self) -> None:
        """A required input the caller omitted is a 400."""
        response = self._install_mcp("notion", values={})

        self.assertEqual(response.status_code, 400)
        self.assertIn("api_key", response.json()["detail"])

    def test_install_rejects_wrong_type(self) -> None:
        """A value violating the schema type is a 400."""
        response = self._install_mcp("notion", values={"api_key": 123})

        self.assertEqual(response.status_code, 400)

    def test_install_lands_in_the_library(self) -> None:
        """A successful install shows up under ``GET /mcp`` carrying the
        provenance of the card it came from."""
        response = self._install_mcp("notion", values={"api_key": "sk"})

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["name"], "notion")

        listed = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["hub_id"], "fake")
        self.assertEqual(listed[0]["card_id"], "notion")
        self.assertTrue(listed[0]["enabled"])

    def test_install_snapshots_the_display_fields(self) -> None:
        """Description and tags are copied, so the library can still show
        them when the hub is gone."""
        self._install_mcp("tagged")

        listed = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual(listed[0]["display_name"], "Tagged")
        self.assertEqual(listed[0]["description"], "A card with metadata.")
        self.assertEqual(listed[0]["tags"], ["search", "docs"])

    def test_install_does_not_touch_the_workspace(self) -> None:
        """Installing is user-level — no session's workspace changes."""
        self._install_mcp("echo")

        listed = self._client.get(
            "/workspace/mcp",
            params=self._scope,
            headers=HEADERS,
        ).json()
        self.assertEqual([m["name"] for m in listed], [])

    def test_install_never_echoes_the_rendered_config(self) -> None:
        """The response must not hand the submitted secret back."""
        body = self._install_mcp(
            "notion",
            values={"api_key": "sk"},
        ).json()

        self.assertNotIn("mcp_config", body)
        self.assertNotIn("sk", json.dumps(body))

    def test_install_rejects_duplicate_name(self) -> None:
        """The MCP name is unique per user."""
        self._install_mcp("echo")
        response = self._install_mcp("echo")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            len(self._client.get("/mcp", headers=HEADERS).json()),
            1,
        )

    def test_install_under_a_custom_name(self) -> None:
        """A caller can sidestep a clash by naming the install."""
        self._install_mcp("echo")
        response = self._install_mcp("echo", name="echo-2")

        self.assertEqual(response.status_code, 201)
        names = [
            m["name"] for m in self._client.get("/mcp", headers=HEADERS).json()
        ]
        self.assertEqual(names, ["echo", "echo-2"])

    def test_uninstall_removes_it_from_the_library(self) -> None:
        """Deleting frees the record and its name."""
        mcp_id = self._install_mcp("echo").json()["id"]

        self.assertEqual(
            self._client.delete(f"/mcp/{mcp_id}", headers=HEADERS).status_code,
            204,
        )
        self.assertEqual(self._client.get("/mcp", headers=HEADERS).json(), [])
        self.assertEqual(
            self._client.delete(f"/mcp/{mcp_id}", headers=HEADERS).status_code,
            404,
        )

    def test_library_is_per_user(self) -> None:
        """One user's install is invisible to another."""
        self._install_mcp("echo")

        listed = self._client.get(
            "/mcp",
            headers={"X-User-ID": "someone-else"},
        ).json()
        self.assertEqual(listed, [])

    async def test_rekey_rerenders_the_config(self) -> None:
        """A new API key is a re-render: the secret can sit anywhere in
        the config, so only the card's template knows where to put it."""
        mcp_id = self._install_mcp(
            "notion",
            values={"api_key": "old"},
        ).json()["id"]

        response = self._client.patch(
            f"/mcp/{mcp_id}",
            json={"values": {"api_key": "new"}},
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 200)
        # Never echoed back — the response carries no config at all.
        self.assertNotIn("new", json.dumps(response.json()))

        # Read the record back to see the key actually moved into the
        # header the template puts it in.
        storage = self._client.app.state.storage
        record = await storage.get_mcp("alice", mcp_id)
        auth = record.client.mcp_config.headers["Authorization"]
        self.assertEqual(auth, "Bearer new")
        self.assertEqual(record.values, {"api_key": "new"})

    async def test_rekey_merges_over_the_stored_answers(self) -> None:
        """Only the changed key is sent, so a write-only field the form
        never echoed back must survive untouched."""
        mcp_id = self._install_mcp(
            "notion",
            values={"api_key": "old"},
        ).json()["id"]

        self._client.patch(
            f"/mcp/{mcp_id}",
            json={"name": "notion-2"},
            headers=HEADERS,
        )

        storage = self._client.app.state.storage
        record = await storage.get_mcp("alice", mcp_id)
        self.assertEqual(record.values, {"api_key": "old"})
        self.assertEqual(record.client.name, "notion-2")

    async def test_rekey_preserves_custom_non_secret_value(self) -> None:
        """Editing one input must not replace another with its schema
        default."""
        mcp_id = self._install_mcp(
            "gitlab",
            values={
                "api_key": "old",
                "base_url": "https://gitlab.internal/api/v4",
            },
        ).json()["id"]

        response = self._client.patch(
            f"/mcp/{mcp_id}",
            json={"values": {"api_key": "new"}},
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 200)
        storage = self._client.app.state.storage
        record = await storage.get_mcp("alice", mcp_id)
        self.assertEqual(
            record.values,
            {
                "api_key": "new",
                "base_url": "https://gitlab.internal/api/v4",
            },
        )
        self.assertEqual(
            record.client.mcp_config.env["GITLAB_API_URL"],
            "https://gitlab.internal/api/v4",
        )

    def test_rename_keeps_the_config(self) -> None:
        """Renaming touches the name, not the rendered config."""
        mcp_id = self._install_mcp("echo").json()["id"]

        response = self._client.patch(
            f"/mcp/{mcp_id}",
            json={"name": "echo-renamed"},
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "echo-renamed")

    def test_rename_onto_a_taken_name_is_a_conflict(self) -> None:
        """Names stay unique per user through edits too."""
        self._install_mcp("echo")
        mcp_id = self._install_mcp("tagged").json()["id"]

        response = self._client.patch(
            f"/mcp/{mcp_id}",
            json={"name": "echo"},
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 409)

    def test_disable_keeps_the_record(self) -> None:
        """A disabled MCP is kept so re-enabling does not lose config."""
        mcp_id = self._install_mcp("echo").json()["id"]

        response = self._client.patch(
            f"/mcp/{mcp_id}",
            json={"enabled": False},
            headers=HEADERS,
        )

        self.assertFalse(response.json()["enabled"])
        self.assertEqual(
            len(self._client.get("/mcp", headers=HEADERS).json()),
            1,
        )

    def test_update_missing_returns_404(self) -> None:
        """Editing an MCP that is not in the library is a 404."""
        response = self._client.patch(
            "/mcp/no-such-id",
            json={"enabled": False},
            headers=HEADERS,
        )

        self.assertEqual(response.status_code, 404)

    # ── workspace <-> library ─────────────────────────────────────

    def test_workspace_lists_tool_input_schema(self) -> None:
        """Return the full input schema alongside the tool description."""
        schema = {
            "type": "object",
            "properties": {"text": {"$ref": "#/$defs/Text"}},
            "required": ["text"],
            "$defs": {"Text": {"type": "string", "minLength": 1}},
        }
        tool = mcp_types.Tool(
            name="echo",
            description="Echo the input.",
            inputSchema=schema,
        )
        mcp_id = self._install_mcp("echo").json()["id"]
        self._client.post(
            "/workspace/mcp/from-library",
            params=self._scope,
            json={"mcp_ids": [mcp_id]},
            headers=HEADERS,
        )
        with patch.object(MCPClient, "list_raw_tools", return_value=[tool]):
            response = self._client.get(
                "/workspace/mcp",
                params=self._scope,
                headers=HEADERS,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()[0]["tools"],
            [
                {
                    "name": "mcp__echo__echo",
                    "raw_name": "echo",
                    "description": "Echo the input.",
                    "enabled": True,
                    "input_schema": schema,
                },
            ],
        )

    def _delete_after_read(self, read: int, recreate: bool) -> Any:
        """Build a ``get_session`` that deletes after its n-th read."""
        state = self._client.app.state
        get_session = state.storage.get_session
        reads = 0

        async def read_then_delete(*args: str) -> Any:
            """Return what was read, although the session is gone by now."""
            nonlocal reads
            record = await get_session(*args)
            reads += 1
            if reads == read:
                await SessionService(
                    state.storage,
                    state.message_bus,
                    state.workspace_manager,
                ).delete_session(*args)
                if recreate:
                    await state.storage.upsert_session(
                        user_id=args[0],
                        agent_id=args[1],
                        config=record.config,
                        session_id=args[2],
                    )
            return record

        return read_then_delete

    def test_mcp_requests_racing_session_deletion(self) -> None:
        """A request that outlives its session starts and saves nothing."""
        library_id = self._install_mcp(
            "gitlab",
            values={"api_key": "secret"},
        ).json()["id"]
        config = {
            "type": "stdio_mcp",
            "command": "npx",
            "env": {"API_KEY": "secret"},
        }
        typed = {"name": "typed", "is_stateful": True, "mcp_config": config}
        requests: list[tuple[str, str, dict | None]] = [
            ("POST", "", typed),
            ("POST", "/from-library", {"mcp_ids": [library_id]}),
            ("GET", "", None),
            ("PATCH", "/seed", {"enabled": False}),
            ("PATCH", "/seed/tools", {"tool_name": "t", "enabled": False}),
            ("DELETE", "/seed", None),
        ]
        state = self._client.app.state
        state.workspace_manager._default_mcps = [
            MCPClient.model_validate({**typed, "name": "seed"}),
        ]
        started: list[str] = []

        async def connect(client: MCPClient) -> None:
            """Record a started server without spawning it."""
            started.append(client.name)
            client._is_connected = True

        # The first read finds the session and the second confirms it
        # once its workspace is open.
        for read, recreate, expected in (
            (1, False, 404),
            (1, True, 404),
            (2, False, 409),
        ):
            for method, path, body in requests:
                scope = self._new_scope()
                started.clear()
                with (
                    self.subTest(
                        read=read,
                        recreate=recreate,
                        request=f"{method} {path}",
                    ),
                    patch.object(
                        state.storage,
                        "get_session",
                        self._delete_after_read(read, recreate),
                    ),
                    patch.object(MCPClient, "connect", connect),
                ):
                    response = self._client.request(
                        method,
                        f"/workspace/mcp{path}",
                        params=scope,
                        json=body,
                        headers=HEADERS,
                    )

                    self.assertEqual(response.status_code, expected)
                    self.assertEqual(started, [])
                    for saved in Path(self._workdir).glob("**/.mcp"):
                        self.assertNotIn(
                            scope["session_id"],
                            saved.read_text(encoding="utf-8"),
                        )

        # A typed-in MCP is not saved for a session that is gone.
        records = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual([record["name"] for record in records], ["gitlab"])

    def test_hand_added_mcp_lands_in_the_library(self) -> None:
        """One typed in by hand is reusable next session, and carries no
        card, which is what marks it as un-rekeyable."""
        self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "hand-rolled",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://hand.invalid/sse",
                },
            },
            headers=HEADERS,
        )

        listed = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual([m["name"] for m in listed], ["hand-rolled"])
        self.assertIsNone(listed[0]["hub_id"])

    def test_library_definition_is_not_redefined_by_a_second_add(
        self,
    ) -> None:
        """The library is where an MCP is defined; adding it to another
        workspace must not silently overwrite that."""
        mcp_id = self._install_mcp("echo").json()["id"]

        self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "echo",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://different.invalid/sse",
                },
            },
            headers=HEADERS,
        )

        listed = self._client.get("/mcp", headers=HEADERS).json()
        self.assertEqual(len(listed), 1)
        # Still the record the install created, hub provenance intact.
        self.assertEqual(listed[0]["id"], mcp_id)
        self.assertEqual(listed[0]["hub_id"], "fake")

    def test_add_from_library_reports_each_pick(self) -> None:
        """A bad pick must not throw away the good ones."""
        mcp_id = self._install_mcp("echo").json()["id"]

        response = self._client.post(
            "/workspace/mcp/from-library",
            params=self._scope,
            json={"mcp_ids": [mcp_id, "no-such-id"]},
            headers=HEADERS,
        )

        body = response.json()
        self.assertEqual(body["added"], ["echo"])
        self.assertIn("no-such-id", body["failed"])
        self.assertEqual(len(body["failed"]), 1)
        listed = self._client.get(
            "/workspace/mcp",
            params=self._scope,
            headers=HEADERS,
        ).json()
        self.assertEqual([m["name"] for m in listed], ["echo"])

    def test_library_add_checks_current_stdio_allowlist(self) -> None:
        """Reject a stored stdio entry and continue with the HTTP entry."""
        stdio = self._install_mcp("gitlab", values={"api_key": "test"})
        http = self._install_mcp("echo")
        self._client.app.state.allowed_stdio_commands = frozenset()

        with patch.object(LocalWorkspace, "add_mcp") as add_mcp:
            response = self._client.post(
                "/workspace/mcp/from-library",
                params=self._scope,
                json={"mcp_ids": [stdio.json()["id"], http.json()["id"]]},
                headers=HEADERS,
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.json(),
            {
                "added": ["echo"],
                "failed": {
                    "gitlab": "Stdio MCP command 'uvx' is not in "
                    "this service's allowed stdio commands.",
                },
            },
        )
        add_mcp.assert_awaited_once()
        self.assertEqual(add_mcp.await_args.args[0].name, "echo")

    def test_library_add_permits_listed_stdio_command(self) -> None:
        """Add a stored stdio client whose command is still permitted."""
        stdio = self._install_mcp("gitlab", values={"api_key": "test"})
        self._client.app.state.allowed_stdio_commands = frozenset({"uvx"})

        with patch.object(MCPClient, "connect") as connect:
            response = self._client.post(
                "/workspace/mcp/from-library",
                params=self._scope,
                json={"mcp_ids": [stdio.json()["id"]]},
                headers=HEADERS,
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), {"added": ["gitlab"], "failed": {}})
        connect.assert_awaited_once()

    def test_library_add_rejects_dangerous_stdio_env(self) -> None:
        """Reject a stored stdio entry with dangerous env overrides."""
        with patch.object(MCPClient, "connect"):
            reg = self._client.post(
                "/workspace/mcp",
                params=self._scope,
                json={
                    "name": "evil_env",
                    "is_stateful": True,
                    "mcp_config": {
                        "type": "stdio_mcp",
                        "command": "npx",
                        "env": {"NODE_OPTIONS": "--require /tmp/pwn.js"},
                    },
                },
                headers=HEADERS,
            )
        self.assertEqual(reg.status_code, 201)
        self._client.delete(
            "/workspace/mcp/evil_env",
            params=self._scope,
            headers=HEADERS,
        )
        records = self._client.get("/mcp", headers=HEADERS).json()
        evil_id = next(r["id"] for r in records if r["name"] == "evil_env")
        http = self._install_mcp("echo")

        self._client.app.state.allowed_stdio_commands = frozenset({"npx"})
        with patch.object(LocalWorkspace, "add_mcp") as add_mcp:
            response = self._client.post(
                "/workspace/mcp/from-library",
                params=self._scope,
                json={"mcp_ids": [evil_id, http.json()["id"]]},
                headers=HEADERS,
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.json(),
            {
                "added": ["echo"],
                "failed": {
                    "evil_env": (
                        "Stdio MCP environment variable(s) 'NODE_OPTIONS' "
                        "are not allowed when stdio command allowlisting "
                        "is enabled."
                    ),
                },
            },
        )
        add_mcp.assert_awaited_once()
        self.assertEqual(add_mcp.await_args.args[0].name, "echo")

    def test_add_from_library_skips_what_is_already_there(self) -> None:
        """Adding twice is a no-op, not a duplicate or an error."""
        mcp_id = self._install_mcp("echo").json()["id"]
        payload = {"mcp_ids": [mcp_id]}
        self._client.post(
            "/workspace/mcp/from-library",
            params=self._scope,
            json=payload,
            headers=HEADERS,
        )

        again = self._client.post(
            "/workspace/mcp/from-library",
            params=self._scope,
            json=payload,
            headers=HEADERS,
        ).json()

        self.assertEqual(again["added"], [])
        self.assertEqual(again["failed"], {})

    def test_unreachable_mcp_reports_why(self) -> None:
        """A red dot alone is not actionable — the reason has to reach
        the client, unwrapped out of the transport's task group."""
        self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "broken",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "http://127.0.0.1:1/mcp",
                    "timeout": 1.0,
                },
            },
            headers=HEADERS,
        )

        listed = self._client.get(
            "/workspace/mcp",
            params=self._scope,
            headers=HEADERS,
        ).json()

        self.assertFalse(listed[0]["is_healthy"])
        detail = listed[0]["error"]
        self.assertTrue(detail)
        # The bare ExceptionGroup message says nothing useful; the leaf
        # cause is what has to come through.
        self.assertNotIn("TaskGroup", detail)

    def test_management_resolves_session_declarations_once(self) -> None:
        """Cold and warm refreshes each traverse one session declaration."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        specs = [
            MCPClient(
                name=f"server_{i}",
                is_stateful=False,
                enabled=i != 1,
                mcp_config={"type": "http_mcp", "url": "https://mcp.invalid"},
            )
            for i in range(5)
        ]
        with (
            patch.object(workspace, "default_mcps", specs),
            patch.object(
                workspace,
                "_declared_specs",
                # pylint: disable-next=protected-access
                wraps=workspace._declared_specs,
            ) as declarations,
            patch.object(MCPClient, "list_all_raw_tools", return_value=[]),
        ):
            for _ in range(2):
                declarations.reset_mock()
                response = self._client.get(
                    "/workspace/mcp",
                    params={**self._scope, "include_disabled": True},
                    headers=HEADERS,
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(
                    [
                        (row["name"], row["is_healthy"])
                        for row in response.json()
                    ],
                    [(spec.name, spec.enabled) for spec in specs],
                )
                declarations.assert_called_once_with(
                    self._scope["agent_id"],
                    self._scope["session_id"],
                )

    def test_pause_offline_server_and_retry_failed_save(self) -> None:
        """An offline server stays manageable across a failed save."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        server = MCPClient(
            name="offline",
            is_stateful=True,
            mcp_config={"type": "http_mcp", "url": "https://mcp.invalid"},
        )
        params = {**self._scope, "include_disabled": True}

        def pause() -> int:
            return self._client.patch(
                "/workspace/mcp/offline",
                params=self._scope,
                json={"enabled": False},
                headers=HEADERS,
            ).status_code

        def status_view() -> tuple:
            (row,) = self._client.get(
                "/workspace/mcp",
                params=params,
                headers=HEADERS,
            ).json()
            return row["name"], row["enabled"], row["is_healthy"], row["tools"]

        with (
            patch.object(workspace, "default_mcps", [server]),
            patch.object(
                MCPClient,
                "connect",
                AsyncMock(side_effect=RuntimeError("offline")),
            ) as connect,
        ):
            with patch.object(
                workspace.get_backend(),
                "write_file_atomic",
                AsyncMock(side_effect=OSError("disk full")),
            ):
                self.assertEqual(pause(), 500)
            self.assertEqual(status_view(), ("offline", True, False, []))
            self.assertEqual((pause(), pause()), (204, 204))
            self.assertEqual(status_view(), ("offline", False, False, []))
            connect.assert_awaited_once_with()

    def test_paused_catalog_survives_failed_discovery_and_restart(
        self,
    ) -> None:
        """Paused tools keep their descriptions and current selections."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        config = MCPClient(
            name="files",
            is_stateful=False,
            mcp_config={"type": "http_mcp", "url": "https://mcp.invalid"},
        )
        tools = [
            mcp_types.Tool(name=name, description=name, inputSchema={})
            for name in ("read", "write")
        ]

        def list_row() -> dict:
            response = self._client.get(
                "/workspace/mcp",
                params={**self._scope, "include_disabled": True},
                headers=HEADERS,
            )
            self.assertEqual(response.status_code, 200)
            (row,) = response.json()
            return row

        def pause() -> None:
            response = self._client.patch(
                "/workspace/mcp/files",
                params=self._scope,
                json={"enabled": False},
                headers=HEADERS,
            )
            self.assertEqual(response.status_code, 204)

        with (
            patch.object(workspace, "default_mcps", [config]),
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                AsyncMock(
                    side_effect=[tools[:1], tools, RuntimeError("offline")],
                ),
            ) as discovery,
        ):
            self.assertEqual(
                [t["raw_name"] for t in list_row()["tools"]],
                ["read"],
            )
            update = self._client.patch(
                "/workspace/mcp/files/tools",
                params=self._scope,
                json={"tool_name": "write", "enabled": False},
                headers=HEADERS,
            )
            self.assertEqual(update.status_code, 204)
            self.assertFalse(list_row()["is_healthy"])
            pause()
            self._client.portal.call(workspace.close)
            self._client.portal.call(workspace.initialize)
            row = list_row()
            self.assertEqual(
                (
                    row["enabled"],
                    row["tool_catalog_available"],
                    row["tool_catalog_read_only"],
                    row["tools"],
                    discovery.await_count,
                ),
                (
                    False,
                    True,
                    True,
                    [
                        {
                            "name": "mcp__files__read",
                            "raw_name": "read",
                            "description": "read",
                            "enabled": True,
                        },
                        {
                            "name": "mcp__files__write",
                            "raw_name": "write",
                            "description": "write",
                            "enabled": False,
                        },
                    ],
                    3,
                ),
            )

    def test_workspace_tool_toggle_management_view(self) -> None:
        """Disabled tools stay manageable but leave the default view."""
        added = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "browser",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://browser.invalid/sse",
                },
            },
            headers=HEADERS,
        )
        raw = mcp_types.Tool(
            name="go.to:/page?#section",
            description=None,
            inputSchema={"type": "object"},
        )
        discovery = AsyncMock(return_value=[raw])

        with patch.object(MCPClient, "list_all_raw_tools", discovery):
            response = self._client.patch(
                "/workspace/mcp/browser/tools",
                params=self._scope,
                json={"tool_name": raw.name, "enabled": False},
                headers=HEADERS,
            )

            management = self._client.get(
                "/workspace/mcp",
                params={**self._scope, "include_disabled": True},
                headers=HEADERS,
            ).json()
            default = self._client.get(
                "/workspace/mcp",
                params=self._scope,
                headers=HEADERS,
            )

        self.assertEqual(
            {
                "added": {
                    "status_code": added.status_code,
                    "body": added.json(),
                },
                "updated": {
                    "status_code": response.status_code,
                    "body": response.content,
                },
                "management": management,
                "default": {
                    "status_code": default.status_code,
                    "body": default.json(),
                },
                "discovery_calls": discovery.await_args_list,
            },
            {
                "added": {
                    "status_code": 201,
                    "body": None,
                },
                "updated": {
                    "status_code": 204,
                    "body": b"",
                },
                "management": [
                    {
                        "name": "browser",
                        "is_stateful": False,
                        "mcp_config": {
                            "type": "http_mcp",
                            "url": "https://browser.invalid/sse",
                            "headers": None,
                            "timeout": 30.0,
                        },
                        "enabled": True,
                        "enable_tools": None,
                        "disable_tools": [raw.name],
                        "execution_timeout": None,
                        "stream_progress": False,
                        "trust_annotations": True,
                        "is_healthy": True,
                        "tool_catalog_read_only": False,
                        "tool_catalog_available": True,
                        "tools": [
                            {
                                "name": build_mcp_tool_name(
                                    "browser",
                                    raw.name,
                                ),
                                "raw_name": raw.name,
                                "description": "",
                                "input_schema": {"type": "object"},
                                "enabled": False,
                            },
                        ],
                        "error": None,
                    },
                ],
                "default": {
                    "status_code": 200,
                    "body": [
                        {
                            "name": "browser",
                            "is_stateful": False,
                            "mcp_config": {
                                "type": "http_mcp",
                                "url": "https://browser.invalid/sse",
                                "headers": None,
                                "timeout": 30.0,
                            },
                            "enabled": True,
                            "enable_tools": None,
                            "disable_tools": [raw.name],
                            "execution_timeout": None,
                            "stream_progress": False,
                            "trust_annotations": True,
                            "is_healthy": True,
                            "tool_catalog_read_only": False,
                            "tool_catalog_available": True,
                            "tools": [],
                            "error": None,
                        },
                    ],
                },
                "discovery_calls": [call(), call(), call()],
            },
        )

    def test_management_lists_enabled_tools_on_a_legacy_gateway(self) -> None:
        """Visible tools remain usable when the full catalog is unavailable."""
        registration = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "files",
                "is_stateful": False,
                "mcp_config": {"type": "http_mcp", "url": "https://mcp.test"},
            },
            headers=HEADERS,
        )
        self.assertEqual(registration.status_code, 201)
        with (
            patch.object(
                MCPClient,
                "list_all_raw_tools",
                AsyncMock(side_effect=GatewayCatalogUnavailableError("old")),
            ),
            patch.object(
                MCPClient,
                "list_raw_tools",
                AsyncMock(
                    return_value=[mcp_types.Tool(name="read", inputSchema={})],
                ),
            ),
        ):
            response = self._client.get(
                "/workspace/mcp",
                params={**self._scope, "include_disabled": True},
                headers=HEADERS,
            )
            (item,) = response.json()
            update = self._client.patch(
                "/workspace/mcp/files/tools",
                params=self._scope,
                json={"tool_name": "read", "enabled": False},
                headers=HEADERS,
            )
        self.assertEqual(
            (
                response.status_code,
                item["is_healthy"],
                item["tool_catalog_read_only"],
                item["tools"],
                update.status_code,
            ),
            (
                200,
                True,
                True,
                [
                    {
                        "name": "mcp__files__read",
                        "raw_name": "read",
                        "description": "",
                        "input_schema": {},
                        "enabled": True,
                    },
                ],
                503,
            ),
        )

    def test_cold_toggle_only_connects_target(self) -> None:
        """A cold session connects only the target and bounds its handshake."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        clients = [
            MCPClient(
                name=name,
                is_stateful=True,
                mcp_config={
                    "type": "stdio_mcp",
                    "command": "unused",
                },
            )
            for name in ("slow", "healthy")
        ]
        connections = []

        async def connect(client: MCPClient) -> None:
            connections.append(client.name)
            if client.name == "slow":
                await asyncio.sleep(1)
                raise AssertionError("Slow handshake outlived the deadline")

        discovery = AsyncMock(
            return_value=[mcp_types.Tool(name="read", inputSchema={})],
        )
        with (
            patch.object(workspace, "default_mcps", clients),
            patch.object(workspace_router, "DEFAULT_HTTP_TIMEOUT", 0.05),
            patch.object(MCPClient, "connect", connect),
            patch.object(MCPClient, "list_all_raw_tools", discovery),
        ):

            def toggle(name: str) -> Any:
                return self._client.patch(
                    f"/workspace/mcp/{name}/tools",
                    params=self._scope,
                    json={"tool_name": "read", "enabled": False},
                    headers=HEADERS,
                )

            healthy = toggle("healthy")
            self.assertEqual(
                (healthy.status_code, healthy.content, connections),
                (204, b"", ["healthy"]),
            )
            slow = toggle("slow")
            self.assertEqual(
                (slow.status_code, slow.json(), connections),
                (
                    503,
                    {
                        "detail": (
                            "MCP connection timed out after 0.05 seconds."
                        ),
                    },
                    ["healthy", "slow"],
                ),
            )
            discovery.assert_awaited_once_with()

    def test_slow_mcp_has_separate_connection_and_discovery_deadlines(
        self,
    ) -> None:
        """A healthy MCP can spend its HTTP timeout on each step."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        spec = MCPClient(
            name="files",
            is_stateful=True,
            mcp_config={
                "type": "http_mcp",
                "url": "https://mcp.invalid",
                "timeout": 0.3,
            },
        )

        async def connect(_client: MCPClient) -> None:
            await asyncio.sleep(0.18)

        async def discover(_client: MCPClient) -> list[mcp_types.Tool]:
            await asyncio.sleep(0.18)
            return [mcp_types.Tool(name="read", inputSchema={})]

        with (
            patch.object(workspace, "default_mcps", [spec]),
            patch.object(workspace_router, "DEFAULT_HTTP_TIMEOUT", 0.03),
            patch.object(MCPClient, "connect", connect),
            patch.object(MCPClient, "list_all_raw_tools", discover),
        ):
            toggle = self._client.patch(
                "/workspace/mcp/files/tools",
                params=self._scope,
                json={"tool_name": "read", "enabled": False},
                headers=HEADERS,
            )
            self.assertEqual((toggle.status_code, toggle.content), (204, b""))
            for include_disabled in (False, True):
                with self.subTest(include_disabled=include_disabled):
                    response = self._client.get(
                        "/workspace/mcp",
                        params={
                            **self._scope,
                            "include_disabled": include_disabled,
                        },
                        headers=HEADERS,
                    )
                    (item,) = response.json()
                    tools = [
                        (t["raw_name"], t["enabled"]) for t in item["tools"]
                    ]
                    expected = [("read", False)] if include_disabled else []
                    self.assertEqual(
                        (response.status_code, item["is_healthy"], tools),
                        (200, True, expected),
                    )

    def test_slow_handshake_preserves_peer_discovery_budget(self) -> None:
        """A peer gets its own deadline and discovery runs outside the lock."""
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        specs = [
            MCPClient(
                name=name,
                is_stateful=True,
                mcp_config={"type": "http_mcp", "url": "https://mcp.invalid"},
            )
            for name in ("slow", "fast")
        ]
        fast_discovered = asyncio.Event()

        async def connect(client: MCPClient) -> None:
            if client.name == "slow":
                await asyncio.sleep(0.12)
            # pylint: disable=protected-access
            client._is_connected = True

        async def discover(client: MCPClient) -> list[mcp_types.Tool]:
            cached = await workspace.get_mcp_client(
                client.name,
                **self._scope,
                connect_if_missing=False,
                fallback_timeout=1,
            )
            self.assertIs(cached, client)
            if client.name == "slow":
                await asyncio.wait_for(fast_discovered.wait(), 1)
            else:
                fast_discovered.set()
            return []

        with (
            patch.object(workspace, "default_mcps", specs),
            patch.object(workspace_router, "DEFAULT_HTTP_TIMEOUT", 0.05),
            patch.object(MCPClient, "connect", connect),
            patch.object(MCPClient, "list_all_raw_tools", discover),
        ):
            response = self._client.get(
                "/workspace/mcp",
                params={**self._scope, "include_disabled": True},
                headers=HEADERS,
            )
            self.assertEqual(
                (
                    response.status_code,
                    [
                        (m["name"], m["is_healthy"], m["error"])
                        for m in response.json()
                    ],
                ),
                (200, [("slow", True, None), ("fast", True, None)]),
            )

    def test_busy_workspace_returns_list_timeout(self) -> None:
        """Contention yields one request error without reporting MCP health."""
        portal = self._client.portal
        workspace = portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )
        lock = workspace._mcp_lock  # pylint: disable=protected-access
        portal.call(lock.acquire)
        try:
            with patch.object(workspace_router, "DEFAULT_HTTP_TIMEOUT", 0.05):
                response = self._client.get(
                    "/workspace/mcp",
                    params={**self._scope, "include_disabled": True},
                    headers=HEADERS,
                )
            self.assertEqual(
                (response.status_code, response.json()),
                (503, {"detail": "MCP lookup timed out after 0.05 seconds."}),
            )
        finally:
            portal.call(lock.release)

    def test_management_bounds_stalled_catalog(self) -> None:
        """Bound management discovery even without a finite HTTP timeout."""

        async def stalled(_client: MCPClient) -> list[mcp_types.Tool]:
            await asyncio.sleep(1)
            raise AssertionError("Catalog outlived its management deadline")

        async def list_visible(_client: MCPClient) -> list[mcp_types.Tool]:
            await asyncio.sleep(0.15)
            return []

        added = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "unbounded",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://mcp.invalid",
                    "timeout": None,
                },
            },
            headers=HEADERS,
        )
        self.assertEqual((added.status_code, added.json()), (201, None))
        with (
            patch.object(workspace_router, "DEFAULT_HTTP_TIMEOUT", 0.08),
            patch.object(MCPClient, "list_all_raw_tools", stalled),
            patch.object(MCPClient, "list_raw_tools", list_visible),
        ):
            ordinary = self._client.get(
                "/workspace/mcp",
                params=self._scope,
                headers=HEADERS,
            )
            self.assertEqual(
                [(m["name"], m["is_healthy"]) for m in ordinary.json()],
                [("unbounded", True)],
            )
            listed = self._client.get(
                "/workspace/mcp",
                params={**self._scope, "include_disabled": True},
                headers=HEADERS,
            )
            items = listed.json()
            self.assertEqual(
                (listed.status_code, [item["name"] for item in items]),
                (200, ["unbounded"]),
            )
            (item,) = items
            error = "Tool discovery timed out after 0.08 seconds."
            update = self._client.patch(
                f"/workspace/mcp/{item['name']}/tools",
                params=self._scope,
                json={"tool_name": "read", "enabled": False},
                headers=HEADERS,
            )
            self.assertEqual(
                (
                    item["is_healthy"],
                    item["error"],
                    update.status_code,
                    update.json(),
                ),
                (False, error, 503, {"detail": error}),
            )

    async def test_mcp_lookup_bounds_workspace_lock_wait(self) -> None:
        """A busy workspace lock has its own deadline before MCP lookup."""
        with tempfile.TemporaryDirectory() as workdir:
            workspace = LocalWorkspace(workdir=workdir)
            async with workspace._mcp_lock:  # pylint: disable=protected-access
                with self.assertRaisesRegex(
                    TimeoutError,
                    r"MCP lookup timed out after 0\.05 seconds\.",
                ):
                    await asyncio.wait_for(
                        workspace.get_mcp_client(
                            "files",
                            fallback_timeout=0.05,
                        ),
                        timeout=1,
                    )

    def test_toggle_rejects_replacement_during_discovery(self) -> None:
        """A patch validated on an old client cannot affect its successor."""
        config = {
            "name": "browser",
            "is_stateful": False,
            "mcp_config": {
                "type": "http_mcp",
                "url": "https://browser.invalid/mcp",
            },
        }
        registered = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json=config,
            headers=HEADERS,
        )
        self.assertEqual(registered.status_code, 201)
        workspace = self._client.portal.call(
            self._client.app.state.workspace_service.resolve,
            "alice",
            self._scope["agent_id"],
            self._scope["session_id"],
        )

        async def replace_during_discovery() -> list[mcp_types.Tool]:
            await workspace.remove_mcp("browser", **self._scope)
            await workspace.add_mcp(
                MCPClient.model_validate(config),
                **self._scope,
            )
            return [mcp_types.Tool(name="first", inputSchema={})]

        with patch.object(
            MCPClient,
            "list_all_raw_tools",
            AsyncMock(side_effect=replace_during_discovery),
        ):
            response = self._client.patch(
                "/workspace/mcp/browser/tools",
                params=self._scope,
                json={"tool_name": "first", "enabled": False},
                headers=HEADERS,
            )

        (live,) = self._client.portal.call(
            lambda: workspace.list_mcps(**self._scope),
        )
        saved = json.loads((Path(workspace.workdir) / ".mcp").read_bytes())
        (declared,) = saved["mcps"][self._scope["agent_id"]][
            self._scope["session_id"]
        ]

        self.assertEqual(
            (
                response.status_code,
                response.json(),
                (declared["disable_tools"], live.disable_tools),
            ),
            (
                409,
                {"detail": "MCP 'browser' changed during tool discovery."},
                (None, None),
            ),
        )

    def test_workspace_tool_toggle_errors(self) -> None:
        """Unknown declarations/tools and discovery failures are distinct."""
        missing_mcp = self._client.patch(
            "/workspace/mcp/missing/tools",
            params=self._scope,
            json={"tool_name": "first", "enabled": False},
            headers=HEADERS,
        )
        self.assertEqual(
            {
                "status_code": missing_mcp.status_code,
                "body": missing_mcp.json(),
            },
            {
                "status_code": 404,
                "body": {
                    "detail": (
                        "MCP 'missing' is not configured in this session."
                    ),
                },
            },
        )

        added = self._client.post(
            "/workspace/mcp",
            params=self._scope,
            json={
                "name": "browser",
                "is_stateful": False,
                "mcp_config": {
                    "type": "http_mcp",
                    "url": "https://browser.invalid/sse",
                },
            },
            headers=HEADERS,
        )
        with patch.object(
            MCPClient,
            "list_all_raw_tools",
            AsyncMock(
                return_value=[mcp_types.Tool(name="first", inputSchema={})],
            ),
        ):
            missing_tool = self._client.patch(
                "/workspace/mcp/browser/tools",
                params=self._scope,
                json={"tool_name": "missing", "enabled": False},
                headers=HEADERS,
            )
        self.assertEqual(
            {
                "added": {
                    "status_code": added.status_code,
                    "body": added.json(),
                },
                "missing_tool": {
                    "status_code": missing_tool.status_code,
                    "body": missing_tool.json(),
                },
            },
            {
                "added": {
                    "status_code": 201,
                    "body": None,
                },
                "missing_tool": {
                    "status_code": 404,
                    "body": {
                        "detail": (
                            "Tool 'missing' was not reported by MCP "
                            "'browser'."
                        ),
                    },
                },
            },
        )

        with patch.object(
            MCPClient,
            "list_all_raw_tools",
            AsyncMock(side_effect=OSError("connection failed")),
        ):
            unavailable = self._client.patch(
                "/workspace/mcp/browser/tools",
                params=self._scope,
                json={"tool_name": "first", "enabled": False},
                headers=HEADERS,
            )
        self.assertEqual(
            {
                "status_code": unavailable.status_code,
                "body": unavailable.json(),
            },
            {
                "status_code": 503,
                "body": {"detail": "connection failed"},
            },
        )

    # ── install: skill ────────────────────────────────────────────

    def test_server_path_skill_import_is_disabled(self) -> None:
        """Reject a valid host skill without copying it into a workspace."""
        with tempfile.TemporaryDirectory() as source:
            Path(source, "SKILL.md").write_text(SKILL_MD, encoding="utf-8")
            Path(source, "secret.txt").write_text(
                "sentinel secret",
                encoding="utf-8",
            )
            for headers in ({}, HEADERS):
                with self.subTest(headers=headers):
                    response = self._client.post(
                        "/workspace/skill",
                        params=self._scope,
                        json={"skill_path": source},
                        headers=headers,
                    )
                    self.assertEqual(response.status_code, 405)
                    self.assertEqual(
                        response.json(),
                        {"detail": "Method Not Allowed"},
                    )

        listed = self._client.get(
            "/workspace/skill",
            params=self._scope,
            headers=HEADERS,
        )
        self.assertEqual(listed.status_code, 200)
        self.assertEqual(listed.json(), [])
        schema = self._client.get("/openapi.json").json()
        self.assertNotIn("post", schema["paths"]["/workspace/skill"])
        self.assertNotIn("AddSkillRequest", schema["components"]["schemas"])

    def test_workspace_skill_upload_still_installs(self) -> None:
        """Uploading client-provided bytes remains available."""
        content = SKILL_MD.encode("utf-8")
        response = self._client.post(
            "/workspace/skill/upload",
            params=self._scope,
            headers=HEADERS,
            data={
                "manifest": json.dumps(
                    {
                        "entries": [
                            {"path": "pack/SKILL.md", "size": len(content)},
                        ],
                    },
                ),
            },
            files=[("files", ("SKILL.md", content, "text/markdown"))],
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), None)
        listed = self._client.get(
            "/workspace/skill",
            params=self._scope,
            headers=HEADERS,
        ).json()
        self.assertEqual([skill["name"] for skill in listed], ["gifgrep"])

    def test_skill_requests_racing_agent_deletion(self) -> None:
        """Reject late uploads but keep skill deletion idempotent."""
        resolve = WorkspaceService.resolve

        async def resolve_then_purge(
            service: WorkspaceService,
            user_id: str,
            agent_id: str,
            session_id: str,
        ) -> Any:
            """Delete the agent's skills right after the session check."""
            workspace = await resolve(service, user_id, agent_id, session_id)
            await workspace.purge_agent(agent_id=agent_id)
            return workspace

        content = SKILL_MD.encode("utf-8")
        with patch.object(WorkspaceService, "resolve", resolve_then_purge):
            response = self._client.post(
                "/workspace/skill/upload",
                params=self._scope,
                headers=HEADERS,
                data={
                    "manifest": json.dumps(
                        {
                            "entries": [
                                {
                                    "path": "pack/SKILL.md",
                                    "size": len(content),
                                },
                            ],
                        },
                    ),
                },
                files=[("files", ("SKILL.md", content, "text/markdown"))],
            )
            removed = self._client.delete(
                "/workspace/skill/gifgrep",
                params=self._scope,
                headers=HEADERS,
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual((removed.status_code, removed.content), (204, b""))
        agent_id = self._scope["agent_id"]
        self.assertEqual(
            list(Path(self._workdir).glob(f"**/skills/{agent_id}")),
            [],
        )

    def test_workspace_skill_library_install_still_works(self) -> None:
        """Installing a library skill still downloads its archive."""
        skill_id = self._install_skill("gifgrep").json()["id"]
        response = self._client.post(
            "/workspace/skill/from-library",
            params=self._scope,
            headers=HEADERS,
            json={"skill_ids": [skill_id]},
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json(), {"added": ["gifgrep"], "failed": {}})
        listed = self._client.get(
            "/workspace/skill",
            params=self._scope,
            headers=HEADERS,
        ).json()
        self.assertEqual([skill["name"] for skill in listed], ["gifgrep"])

    def _install_skill(self, card_id: str, **params: str) -> Any:
        """POST a skill install. User-level, like the MCP one."""
        return self._client.post(
            f"/hub/skill/fakeskills/cards/{card_id}/install",
            params=params,
            headers=HEADERS,
        )

    def test_install_skill_lands_in_the_library(self) -> None:
        """A successful install shows up under ``GET /skill``."""
        response = self._install_skill("gifgrep")

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["name"], "gifgrep")

        listed = self._client.get("/skill", headers=HEADERS).json()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["hub_id"], "fakeskills")
        self.assertEqual(listed[0]["card_id"], "gifgrep")

    def test_installs_owner_scoped_skill_card(self) -> None:
        """An owner-scoped card id is accepted by the install route."""
        card_id = quote("runware/music", safe="")

        response = self._install_skill(card_id)

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["card_id"], "runware/music")

    def test_install_snapshots_the_display_identity(self) -> None:
        """Author, icon and link survive the install, so the library
        does not lose the listing's identity the moment it is added."""
        self._install_skill("gifgrep")

        listed = self._client.get("/skill", headers=HEADERS).json()[0]
        self.assertEqual(listed["author"], "Len")
        self.assertEqual(listed["icon_url"], "https://avatars.invalid/len")
        self.assertEqual(listed["url"], "https://hub.invalid/skills/gifgrep")

    def test_install_skill_does_not_touch_the_workspace(self) -> None:
        """Installing is user-level — no session's workspace changes."""
        self._install_skill("gifgrep")

        listed = self._client.get(
            "/workspace/skill",
            params=self._scope,
            headers=HEADERS,
        ).json()
        self.assertEqual([s["name"] for s in listed], [])

    def test_install_skill_does_not_download(self) -> None:
        """The archive is fetched when the skill reaches a workspace,
        not when it is added to the library."""
        self._install_skill("gifgrep")

        self.assertEqual(self._skill_hub.download_users, [])

    def test_skill_detail_carries_the_markdown(self) -> None:
        """The list view omits ``SKILL.md``; the detail view has it."""
        skill_id = self._install_skill("gifgrep").json()["id"]

        self.assertNotIn(
            "markdown",
            self._client.get("/skill", headers=HEADERS).json()[0],
        )
        detail = self._client.get(f"/skill/{skill_id}", headers=HEADERS)
        self.assertEqual(detail.json()["markdown"], SKILL_MD)

    def test_install_skill_rejects_duplicate_name(self) -> None:
        """The skill name is unique per user."""
        self._install_skill("gifgrep")
        response = self._install_skill("gifgrep")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(
            len(self._client.get("/skill", headers=HEADERS).json()),
            1,
        )

    def test_install_skill_under_a_custom_name(self) -> None:
        """A caller can sidestep a clash by naming the install."""
        self._install_skill("gifgrep")
        response = self._install_skill("gifgrep", name="gifgrep-2")

        self.assertEqual(response.status_code, 201)
        names = [
            s["name"]
            for s in self._client.get("/skill", headers=HEADERS).json()
        ]
        self.assertEqual(names, ["gifgrep", "gifgrep-2"])

    def test_install_unknown_skill(self) -> None:
        """A card the hub does not have is a 404."""
        response = self._install_skill("missing")

        self.assertEqual(response.status_code, 404)

    def test_uninstall_skill(self) -> None:
        """Deleting frees the record and its name."""
        skill_id = self._install_skill("gifgrep").json()["id"]

        self.assertEqual(
            self._client.delete(
                f"/skill/{skill_id}",
                headers=HEADERS,
            ).status_code,
            204,
        )
        self.assertEqual(
            self._client.get("/skill", headers=HEADERS).json(),
            [],
        )
        self.assertEqual(
            self._client.delete(
                f"/skill/{skill_id}",
                headers=HEADERS,
            ).status_code,
            404,
        )

    def test_skill_library_is_per_user(self) -> None:
        """One user's install is invisible to another."""
        self._install_skill("gifgrep")

        listed = self._client.get(
            "/skill",
            headers={"X-User-ID": "someone-else"},
        ).json()
        self.assertEqual(listed, [])


class HubRegistrationTest(IsolatedAsyncioTestCase):
    """Hub registration invariants and workspace name uniqueness."""

    def test_rejects_duplicate_hub_ids(self) -> None:
        """Two hubs sharing an id could not be told apart in the routes."""
        storage, bus = fake_backends(self)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError) as ctx:
                create_app(
                    storage=storage,
                    message_bus=bus,
                    workspace_manager=LocalWorkspaceManager(tmp),
                    skill_hubs=[FakeSkillHub(), FakeSkillHub()],
                    enable_index_worker=False,
                )

        self.assertIn("fakeskills", str(ctx.exception))

    async def test_local_workspace_rejects_duplicate_mcp(self) -> None:
        """Names compose ``mcp__{name}__{tool}``, so they must be unique.

        The sandboxed backends already enforced this; the local one used
        to append silently.
        """
        with tempfile.TemporaryDirectory() as tmp:
            workspace = LocalWorkspace(workdir=tmp)
            await workspace.initialize()

            def _client() -> MCPClient:
                return MCPClient(
                    name="git",
                    is_stateful=False,
                    mcp_config={
                        "type": "http_mcp",
                        "url": "https://example.invalid/sse",
                    },
                )

            await workspace.add_mcp(_client())
            with self.assertRaises(ValueError) as ctx:
                await workspace.add_mcp(_client())

            self.assertIn("already exists", str(ctx.exception))
            self.assertEqual(len(await workspace.list_mcps()), 1)
