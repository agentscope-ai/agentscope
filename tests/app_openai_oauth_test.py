# -*- coding: utf-8 -*-
"""Exercise the App's OAuth boundary without real accounts or model calls."""
import asyncio
import time
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from redis_test_support import fake_backends
from model_openai_oauth_test import _completed, _events, _TEXT

from agentscope.app import OpenAIOAuthConfig, create_app
from agentscope.app._bus_ops import enqueue_chat_input
from agentscope.app._service._model import get_model, get_oauth_model
from agentscope.app._service._oauth import OAUTH
from agentscope.app._types import AgentMiddlewareFactory
from agentscope.app.storage import (
    AgentData,
    AgentRecord,
    AsyncSQLAlchemyStorage,
    ChatModelConfig,
)
from agentscope.message import AssistantMsg, Base64Source, DataBlock, UserMsg
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.credential import OpenAIOAuthCredential
from agentscope.credential._openai_oauth import _session, _storage
from agentscope.credential._openai_oauth._credential import OAuthModel

_ROOT = "/credential/openai-oauth"
_ORIGIN = "https://agent.example"
_HEADERS = {
    "origin": _ORIGIN,
    "x-agentscope-user": "owner",
    "x-agentscope-session": "test-session",
    "x-agentscope-gateway": "g" * 40,
    "x-user-id": "impostor",
}


class _OAuthTestCase(IsolatedAsyncioTestCase):
    """Use a real ASGI lifespan, isolated key and temporary storage."""

    app: FastAPI
    client: TestClient
    cid: str
    url: str
    payload: dict

    def setup_app(
        self,
        sql: bool = False,
        local: bool = False,
        owner: str | None = "owner",
        factory: AgentMiddlewareFactory | None = None,
    ) -> None:
        """Build a gateway or a trusted desktop with isolated storage."""
        directory = TemporaryDirectory()  # pylint: disable=consider-using-with
        root = self.enterContext(directory)
        self.enterContext(
            patch.object(
                _storage,
                "user_config_path",
                return_value=Path(root),
            ),
        )
        self.enterContext(
            patch.object(_storage, "_key", return_value=Fernet.generate_key()),
        )
        storage, bus = fake_backends(self)
        desktop = "http://127.0.0.1:5173"
        self.app = create_app(
            storage=AsyncSQLAlchemyStorage("sqlite+aiosqlite://")
            if sql
            else storage,
            message_bus=bus,
            extra_agent_middlewares=factory,
            workspace_manager=LocalWorkspaceManager(root),
            openai_oauth=OpenAIOAuthConfig(
                "local_browser" if local else "manual_callback",
                owner,
                desktop if local else _ORIGIN,
                "" if local else "g" * 40,
            ),
        )
        if local:
            self.client = self.enterContext(
                TestClient(
                    self.app,
                    base_url="http://127.0.0.1:8000",
                    client=("127.0.0.1", 1234),
                    headers={"origin": desktop, "x-user-id": "owner"},
                ),
            )
            return
        self.client = self.enterContext(
            TestClient(
                self.app,
                base_url=_ORIGIN,
                headers=_HEADERS,
            ),
        )
        res = self.client.get(f"{_ROOT}/capabilities")
        self.assertEqual(res.json(), {"mode": "manual_callback"})
        self.client.headers["x-agentscope-csrf"] = res.cookies[
            "__Host-agentscope-csrf"
        ]

    def begin(self, cid: str | None = None) -> dict:
        """Start a browserless registration and build the provider response."""
        res = self.client.post(
            f"{_ROOT}/login",
            json={"credential_id": cid} if cid else {"name": "My ChatGPT"},
        )
        self.assertEqual(res.status_code, 202, res.text)
        data = res.json()
        self.cid = data["credential_id"]
        self.url = f"{_ROOT}/{self.cid}"
        query = parse_qs(urlsplit(data["authorization_url"]).query)
        args = {"code": "test-code", "state": query["state"][0]}
        if not cid:
            args["client_id"] = "issued"
        else:
            self.assertEqual(query["client_id"], ["issued"])
        self.payload = {
            "callback_url": query["redirect_uri"][0] + "?" + urlencode(args),
            "attempt_id": data["attempt_id"],
        }
        return data

    async def authorize(self) -> None:
        """Run a real PKCE exchange against a stub transport."""
        with (
            patch.object(_session, "verify", return_value="person"),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(
                    200,
                    json={
                        "access_token": "secret",
                        "refresh_token": "refresh",
                        "id_token": "identity",
                        "scope": _session.DIRECT,
                        "expires_in": 3600,
                        "token_type": "Bearer",
                    },
                ),
            ) as exchange,
        ):
            res = self.client.post(f"{self.url}/complete", json=self.payload)
            self.assertEqual(res.status_code, 202, res.text)
            self.assertEqual(
                self.client.post(
                    f"{self.url}/complete",
                    json=self.payload,
                ).status_code,
                409,
            )
            for _ in range(100):
                state = self.client.get(f"{self.url}/status").json()
                if state["attempt"]["phase"] == "succeeded":
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(
                state,
                {
                    "connection": "connected",
                    "can_refresh": True,
                    "credential_id": self.cid,
                    "account_hint": None,
                    "attempt": {
                        "attempt_id": self.payload["attempt_id"],
                        "phase": "succeeded",
                        "error_code": None,
                        "expires_at": state["attempt"]["expires_at"],
                    },
                },
            )
            exchange.assert_called_once()


class LocalProfileTest(_OAuthTestCase):
    """Check local profile switching and concurrent authorization."""

    def test_switch_desktop_user(self) -> None:
        """The setup probe must accept both local profiles."""
        self.setup_app(local=True, owner=None)
        for user_id in ("owner", "other", "owner"):
            headers = {"x-user-id": user_id}
            self.assertEqual(
                self.client.get("/health", headers=headers).status_code,
                200,
            )
            self.assertEqual(
                self.client.get(
                    f"{_ROOT}/capabilities",
                    headers=headers,
                ).json(),
                {"mode": "local_browser"},
            )

    def test_local_client_compatibility(self) -> None:
        """Support old UI addresses and ordinary local API clients."""
        self.setup_app(local=True, owner=None)
        for host in ("localhost:8000", "127.0.0.1:8000"):
            for path in ("/health", "/credential/", f"{_ROOT}/capabilities"):
                res = self.client.get(path, headers={"host": host})
                self.assertEqual(res.status_code, 200, (host, path))
        del self.client.headers["origin"]
        for path in ("/health", "/credential/"):
            self.assertEqual(self.client.get(path).status_code, 200)
        for path in (f"{_ROOT}/capabilities", "/chat/"):
            self.assertEqual(self.client.post(path).status_code, 403)
        self.assertEqual(
            self.client.get(f"{_ROOT}/capabilities").status_code,
            403,
        )

    def test_profile_boundary(self) -> None:
        """Profiles retain strict loopback and signed ASR checks."""
        with self.assertRaises(ValueError):
            OpenAIOAuthConfig("manual_callback", None, _ORIGIN, "k" * 40)
        with self.assertRaises(ValueError):
            OpenAIOAuthConfig("local_browser", " ", "http://localhost")
        self.setup_app(local=True, owner=None)
        for headers in (
            {"origin": "http://localhost:5173"},
            {"host": "other:8000"},
            {"x-user-id": " "},
            [("x-user-id", "a"), ("x-user-id", "b")],
        ):
            self.assertEqual(
                self.client.get("/health", headers=headers).status_code,
                403,
            )
        self.assertEqual(
            self.client.post(f"{_ROOT}/login", json={"name": "a"}).status_code,
            400,
        )
        url = "ws://127.0.0.1:8000/asr/realtime"
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect(url, headers={"origin": "x"}):
                self.fail("Unexpected origin accepted")
        with self.client.websocket_connect(url) as ws:
            ws.send_json(
                {
                    "type": "start",
                    "credential_id": "test",
                    "model": "asr",
                    "sample_rate": 16000,
                },
            )
            self.assertEqual(
                ws.receive_json(),
                {"type": "error", "detail": "Realtime ASR token is required."},
            )

    def test_independent_login_startup(self) -> None:
        """One slow registration must not serialize unrelated profiles."""
        self.setup_app(local=True, owner=None)
        service = self.app.state.oauth
        save = service.storage.upsert_credential
        entered = asyncio.Event()
        release = asyncio.Event()

        async def delayed(user: str, cred: OpenAIOAuthCredential) -> str:
            if user == "owner":
                entered.set()
                await release.wait()
            return await save(user, cred)

        async def run() -> None:
            task = asyncio.create_task(
                service.start("owner", "tab", "A", None),
            )
            try:
                await asyncio.wait_for(entered.wait(), 2)
                with self.assertRaises(HTTPException) as error:
                    await asyncio.wait_for(
                        service.start("owner", "tab", "duplicate", None),
                        2,
                    )
                self.assertEqual(error.exception.detail["code"], "login_busy")
                other = await asyncio.wait_for(
                    service.start("other", "tab", "B", None),
                    2,
                )
                self.assertEqual(other["phase"], "waiting")
            finally:
                release.set()
                await task
                await service.close()

        with (
            patch.object(service.storage, "upsert_credential", delayed),
            patch.object(_session, "authorize", side_effect=PermissionError),
        ):
            self.client.portal.call(run)

    def test_parallel_desktop_logins(self) -> None:
        """A pending grant belongs to its initiating profile and tab."""
        self.setup_app(local=True, owner=None)
        self.client.headers["x-agentscope-oauth-tab"] = "a" * 32
        other = {"x-user-id": "other"}
        tab = {"x-agentscope-oauth-tab": "b" * 32}

        async def wait(*_: object) -> None:
            await asyncio.Event().wait()

        def login(headers: dict) -> dict:
            response = self.client.post(
                f"{_ROOT}/login",
                json={"name": "ChatGPT"},
                headers=headers,
            )
            self.assertEqual(response.status_code, 202, response.text)
            return response.json()

        with patch.object(_session, "authorize", side_effect=wait):
            first = login({})
            second = login(other)
            self.assertNotEqual(
                first["credential_id"],
                second["credential_id"],
            )
            path = f"{_ROOT}/{first['credential_id']}"
            payload = {"attempt_id": first["attempt_id"]}
            res = self.client.get(f"{path}/status", headers=tab)
            self.assertIsNone(res.json()["attempt"])
            for headers in (other, tab):
                res = self.client.post(
                    f"{path}/cancel",
                    headers=headers,
                    json=payload,
                )
                self.assertEqual(res.status_code, 404)
            res = self.client.post(f"{path}/cancel", json=payload)
            self.assertEqual(res.json()["phase"], "cancelled")
            service = self.app.state.oauth
            attempts = service._attempts  # pylint: disable=protected-access
            third = {"x-user-id": "third"}
            old = login(third)
            cancelled = self.client.post(
                f"{_ROOT}/{old['credential_id']}/cancel",
                headers=third,
                json={"attempt_id": old["attempt_id"]},
            )
            self.assertEqual(cancelled.json()["phase"], "cancelled")

            with patch("agentscope.app._service._oauth.time") as clock:
                clock.time.return_value = cancelled.json()["expires_at"] + 1
                expired = self.client.get(f"{path}/status", params=payload)
                self.assertEqual(expired.status_code, 404)
                self.assertEqual(set(attempts), {"other", "third"})
                login({})
                self.assertEqual(set(attempts), {"other", "owner"})
            res = self.client.get(
                f"{_ROOT}/{second['credential_id']}/status",
                headers=other,
            )
            self.assertEqual(res.json()["attempt"]["phase"], "waiting")
            self.client.portal.call(service.close)
            self.assertEqual(attempts, {})

    def test_desktop_redis_ownership(self) -> None:
        """Redis keys isolate profiles."""
        self.setup_app(local=True, owner=None)
        self.check_profile_ownership()

    def test_desktop_sql_ownership(self) -> None:
        """Global SQL IDs still require the correct owner."""
        self.setup_app(sql=True, local=True, owner=None)
        self.check_profile_ownership()

    def check_profile_ownership(self) -> None:
        """Exercise a pre-existing connection after switching profiles."""
        self.client.headers["x-agentscope-oauth-tab"] = "a" * 32
        call = self.client.portal.call
        storage = self.app.state.storage
        cid = call(
            storage.upsert_credential,
            "owner",
            OpenAIOAuthCredential(name="Old", profile="app_existing"),
        )
        url = f"{_ROOT}/{cid}"
        before = self.client.get("/credential/").json()
        self.assertEqual(before["total"], 1)
        self.client.headers["x-user-id"] = "other"
        self.assertEqual(
            self.client.get("/credential/").json(),
            {"credentials": [], "total": 0},
        )
        for res in (
            self.client.get(f"{url}/status"),
            self.client.get(f"{url}/models"),
            self.client.post(f"{_ROOT}/login", json={"credential_id": cid}),
            self.client.post(f"{url}/logout"),
            self.client.delete(url),
        ):
            self.assertEqual(res.status_code, 404, res.text)
            self.assertEqual(
                res.json()["detail"]["code"],
                "credential_not_found",
            )
        config = ChatModelConfig(
            type=OAUTH,
            credential_id=cid,
            model="example",
            model_class="openai_response",
            parameters={},
        )
        agent = call(
            storage.upsert_agent,
            "other",
            AgentRecord(user_id="other", data=AgentData(name="chat")),
        )
        res = self.client.post(
            "/sessions/",
            json={"agent_id": agent, "chat_model_config": config.model_dump()},
        )
        self.assertEqual(res.status_code, 404, res.text)
        state = self.app.state
        with self.assertRaises(HTTPException) as error:
            call(state.chat_service.check_oauth_connection, "other", cid)
        self.assertEqual(error.exception.status_code, 404)

        async def execute() -> None:
            async with AsyncExitStack() as stack:
                await get_oauth_model(
                    "other",
                    config,
                    None,
                    state.resource_access_service,
                    stack,
                )

        with self.assertRaises(HTTPException) as error:
            call(execute)
        self.assertEqual(error.exception.status_code, 404)
        self.client.headers["x-user-id"] = "owner"
        self.assertEqual(self.client.get("/credential/").json(), before)
        self.assertEqual(self.client.get(f"{url}/status").status_code, 200)


class AppOAuthTest(_OAuthTestCase):
    """Exercise fixed owners, gateways and chat execution."""

    def test_desktop(self) -> None:
        """Only a trusted desktop can start the SDK browser listener."""
        self.setup_app(local=True)
        for headers in (
            {"host": "other:8000"},
            {"origin": "http://127.0.0.1:9999"},
            {"origin": ""},
            {"x-user-id": "other"},
        ):
            self.assertEqual(
                self.client.get(
                    f"{_ROOT}/capabilities",
                    headers=headers,
                ).status_code,
                403,
            )
        with patch.object(
            _session,
            "authorize",
            side_effect=PermissionError,
        ) as browser:
            res = self.client.post(f"{_ROOT}/login", json={"name": "local"})
            self.assertEqual(res.status_code, 202, res.text)
            data = res.json()
            self.assertNotIn("authorization_url", data)
            cid = data["credential_id"]
            state = self.client.get(f"{_ROOT}/{cid}/status").json()
            self.assertEqual(
                state["attempt"]["error_code"],
                "access_denied",
            )
            browser.assert_awaited_once()

    def test_desktop_download(self) -> None:
        """Native downloads lack custom headers and use signed URLs."""
        self.setup_app(local=True)
        query = {"agent_id": "a", "session_id": "s", "path": "data.txt"}
        service = self.app.state.workspace_service
        with patch.object(service, "resolve") as resolve:
            minted = self.client.post(
                "/workspace/files/download-token",
                params=query,
            )
            self.assertEqual(minted.status_code, 200, minted.text)
            token = minted.json()["token"]
            self.client.headers.clear()
            self.assertEqual(
                self.client.get(
                    "/workspace/files",
                    params={**query, "token": "invalid"},
                ).status_code,
                401,
            )
            self.assertEqual(
                self.client.get(
                    "/credential/",
                    params={"token": token},
                ).status_code,
                403,
            )
            resolve.reset_mock()
            resolve.side_effect = HTTPException(404, "workspace gone")
            res = self.client.get(
                "/workspace/files",
                params={**query, "token": token},
            )
            self.assertEqual(res.json(), {"detail": "workspace gone"})
            resolve.assert_awaited_once_with("owner", "a", "s")

    def test_session_expiry_and_denial(self) -> None:
        """Even another valid site session cannot claim this attempt."""
        self.setup_app()
        start = self.begin()
        other = {"x-agentscope-session": "second"}
        path = f"{self.url}/status"
        check = self.client.get(
            path,
            params={"attempt_id": start["attempt_id"]},
            headers=other,
        )
        self.assertEqual(check.status_code, 404)
        other["x-agentscope-csrf"] = check.cookies["__Host-agentscope-csrf"]
        with patch.object(httpx, "post") as exchange:
            self.assertEqual(
                self.client.post(
                    f"{self.url}/complete",
                    json=self.payload,
                    headers=other,
                ).status_code,
                404,
            )
            url = self.payload["callback_url"]
            denied = url.replace("code=test-code", "error=access_denied")
            res = self.client.post(
                f"{self.url}/complete",
                json={**self.payload, "callback_url": denied},
            )
            self.assertEqual(res.json()["error_code"], "access_denied")
            start = self.begin()
            with patch(
                "agentscope.app._service._oauth.time",
            ) as clock:
                clock.time.return_value = start["expires_at"] + 1
                res = self.client.post(
                    f"{self.url}/complete",
                    json=self.payload,
                )
            self.assertEqual(res.status_code, 410)
            exchange.assert_not_called()

    def test_storage_failure(self) -> None:
        """A failed start must not leave an unreported credential."""
        self.setup_app()
        with patch.object(
            _session.PendingLogin,
            "start",
            side_effect=OSError("keyring unavailable"),
        ):
            res = self.client.post(f"{_ROOT}/login", json={"name": "ChatGPT"})
        self.assertEqual(res.status_code, 503)
        self.assertEqual(
            self.client.get("/credential/").json(),
            {"credentials": [], "total": 0},
        )

    def test_boundary(self) -> None:
        """A browser username cannot substitute for gateway authentication."""
        self.setup_app()
        for headers in (
            {"origin": "https://other.test"},
            {"x-agentscope-user": "other"},
            {"x-agentscope-gateway": "invalid"},
            {"x-agentscope-session": ""},
            {"x-agentscope-csrf": "invalid"},
        ):
            self.assertEqual(
                self.client.post(
                    f"{_ROOT}/login",
                    headers=headers,
                    json={"name": "new"},
                ).status_code,
                403,
            )
        self.assertEqual(
            self.client.get("/credential/").json(),
            {"credentials": [], "total": 0},
        )

    def test_private_binding_and_cancel(self) -> None:
        """Never return a profile or reflect an invalid callback URL."""
        self.setup_app()
        self.begin()
        view = self.client.get("/credential/").json()["credentials"][0]
        self.assertEqual(view["user_id"], "owner")
        self.assertEqual(view["data"], {"type": OAUTH, "name": "My ChatGPT"})
        for body in (
            {"type": OAUTH, "profile": "default"},
            {"type": "openai_credential", "id": self.cid, "api_key": "x"},
        ):
            self.assertEqual(
                self.client.post(
                    "/credential/",
                    json={"data": body},
                ).status_code,
                400,
            )
            self.assertEqual(
                self.client.patch(
                    f"/credential/{self.cid}",
                    json={"data": body},
                ).status_code,
                400,
            )
        self.assertEqual(
            self.client.delete(
                f"/credential/{self.cid}",
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                f"{self.url}/complete",
                json=self.payload,
                headers={"x-agentscope-session": "other"},
            ).status_code,
            403,
        )
        for url in (
            "https://example.test/?code=test-code",
            self.payload["callback_url"] + "&state=duplicate",
            self.payload["callback_url"] + "&code=duplicate",
            self.payload["callback_url"].replace("127.0.0.1", "localhost"),
        ):
            response = self.client.post(
                f"{self.url}/complete",
                json={**self.payload, "callback_url": url},
            )
            self.assertEqual(
                response.json(),
                {
                    "detail": {
                        "code": "invalid_callback",
                        "message": "invalid callback",
                    },
                },
            )
        self.assertEqual(
            self.client.post(
                f"{self.url}/cancel",
                json={"attempt_id": self.payload["attempt_id"]},
            ).json()["phase"],
            "cancelled",
        )
        self.assertEqual(
            self.client.post(
                f"{self.url}/complete",
                json=self.payload,
            ).status_code,
            409,
        )
        self.check_delete(confirmed=True)

    def check_delete(self, *, confirmed: bool) -> None:
        """Return the revocation outcome even after removing the record."""
        response = self.client.delete(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"deleted": True, "revocation_confirmed": confirmed},
        )
        status = self.client.get(f"{self.url}/status")
        self.assertEqual(status.status_code, 404)

    def test_commit_cannot_be_cancelled(self) -> None:
        """Prevent a second submission or logout during token exchange."""
        self.setup_app()
        self.begin()
        release = asyncio.Event()
        portal = self.client.portal

        async def commit(*_: object, **__: object) -> None:
            await release.wait()

        with patch.object(
            _session.PendingLogin,
            "commit",
            side_effect=commit,
        ) as exchange:
            try:
                for path, body, expected in (
                    ("complete", self.payload, 202),
                    ("complete", self.payload, 409),
                    (
                        "cancel",
                        {"attempt_id": self.payload["attempt_id"]},
                        409,
                    ),
                    ("logout", {}, 409),
                ):
                    res = self.client.post(f"{self.url}/{path}", json=body)
                    self.assertEqual(res.status_code, expected, res.text)
                exchange.assert_awaited_once()
            finally:
                portal.call(release.set)

    def test_manual_login_retry_returns_authorization_url(self) -> None:
        """Retrying a waiting manual login returns its URL only while open."""
        self.setup_app()
        first = self.begin()

        retry = self.client.post(
            f"{_ROOT}/login",
            json={"credential_id": self.cid},
        )
        self.assertEqual(retry.status_code, 202, retry.text)
        self.assertEqual(retry.json(), first)

        other = {"x-agentscope-session": "second"}
        probe = self.client.get(f"{_ROOT}/capabilities", headers=other)
        other["x-agentscope-csrf"] = probe.cookies["__Host-agentscope-csrf"]
        conflict = self.client.post(
            f"{_ROOT}/login",
            json={"credential_id": self.cid},
            headers=other,
        )
        self.assertEqual(conflict.status_code, 409)
        self.assertEqual(conflict.json()["detail"]["code"], "login_busy")

        release = asyncio.Event()
        portal = self.client.portal

        async def commit(*_: object, **__: object) -> None:
            await release.wait()

        with patch.object(
            _session.PendingLogin,
            "commit",
            side_effect=commit,
        ):
            try:
                complete = self.client.post(
                    f"{self.url}/complete",
                    json=self.payload,
                )
                self.assertEqual(complete.status_code, 202, complete.text)
                committing = self.client.post(
                    f"{_ROOT}/login",
                    json={"credential_id": self.cid},
                )
                self.assertEqual(committing.status_code, 202, committing.text)
                body = committing.json()
                self.assertEqual(body["attempt_id"], first["attempt_id"])
                self.assertEqual(body["phase"], "committing")
                self.assertNotIn("authorization_url", body)
            finally:
                portal.call(release.set)

    def test_local_login_retry_omits_authorization_url(self) -> None:
        """Retrying a waiting local login never exposes a manual URL."""
        self.setup_app(local=True)

        async def wait(*_: object) -> None:
            await asyncio.Event().wait()

        with patch.object(_session, "authorize", side_effect=wait):
            first = self.client.post(f"{_ROOT}/login", json={"name": "local"})
            self.assertEqual(first.status_code, 202, first.text)
            first_body = first.json()
            self.assertNotIn("authorization_url", first_body)

            retry = self.client.post(
                f"{_ROOT}/login",
                json={"credential_id": first_body["credential_id"]},
            )
            self.assertEqual(retry.status_code, 202, retry.text)
            retry_body = retry.json()
            self.assertEqual(retry_body, first_body)
            self.assertNotIn("authorization_url", retry_body)

    async def test_catalog_and_billing(self) -> None:
        """Only the leased interactive primary accepts this credential."""
        self.setup_app()
        self.begin()
        await self.authorize()
        access = self.app.state.resource_access_service
        config = ChatModelConfig(
            type=OAUTH,
            credential_id=self.cid,
            model="example",
            model_class="openai_response",
            parameters={},
        )
        with patch.object(
            OpenAIOAuthCredential,
            "fetch_models",
            new=AsyncMock(return_value=[OAuthModel("example", "First", None)]),
        ):
            self.assertEqual(
                self.client.get(f"{self.url}/models").json(),
                {
                    "models": [
                        {
                            "name": "example",
                            "label": "First",
                            "model_class": "openai_response",
                            "card": None,
                        },
                    ],
                },
            )
            async with AsyncExitStack() as stack:
                for changes, fallback in (
                    ({}, config),
                    ({"parameters": {"temperature": 1}}, None),
                    ({"model": "absent"}, None),
                    ({"model_class": "openai_chat"}, None),
                ):
                    with self.assertRaises(HTTPException):
                        await get_oauth_model(
                            "owner",
                            config.model_copy(update=changes),
                            fallback,
                            access,
                            stack,
                        )
                with self.assertRaises(HTTPException):
                    await get_model("owner", config, access)
                model = await get_oauth_model(
                    "owner",
                    config,
                    None,
                    access,
                    stack,
                )
                self.assertFalse(model.allow_agent_recovery)
                self.assertEqual(
                    self.client.post(
                        f"{self.url}/logout",
                    ).status_code,
                    409,
                )

    async def test_sql_reconnect_and_logout(self) -> None:
        """Retain the stable id and distinguish unconfirmed revocation."""
        self.setup_app(sql=True)
        self.begin()
        await self.authorize()
        first = self.cid
        self.begin(first)
        await self.authorize()
        self.assertEqual(self.cid, first)
        self.assertEqual(self.client.delete(self.url).status_code, 409)
        with patch.object(_session, "discover", side_effect=ValueError):
            self.assertEqual(
                self.client.post(f"{self.url}/logout").json(),
                {
                    "local_signed_out": True,
                    "revocation_confirmed": False,
                },
            )
        self.check_delete(confirmed=False)

    async def test_delete_after_uncertain_refresh(self) -> None:
        """A disconnected profile can still hold a renewable grant."""
        self.setup_app()
        self.begin()
        await self.authorize()
        credential = self.client.portal.call(
            self.app.state.oauth.credential,
            "owner",
            self.cid,
        )
        store = _storage.storage(credential.profile)
        assert store is not None
        with store.locked() as record:
            record["refreshing"] = True
            store.save(record)
        with patch.object(_session, "discover", side_effect=ValueError):
            self.check_delete(confirmed=False)
        self.assertNotIn("tokens", store.read())

    async def _chat_setup(self) -> tuple[str, dict]:
        """Create an agent and an authorized model using the test gateway."""
        self.setup_app()
        self.begin()
        await self.authorize()
        return self._agent_and_config()

    def _agent_and_config(self) -> tuple[str, dict]:
        """Select the test profile for an interactive reply."""
        storage = self.app.state.storage
        portal = self.client.portal
        agent = portal.call(
            storage.upsert_agent,
            "owner",
            AgentRecord(user_id="owner", data=AgentData(name="chat")),
        )
        config = {
            "type": OAUTH,
            "credential_id": self.cid,
            "model": "selected",
            "model_class": "openai_response",
            "parameters": {},
        }
        return agent, config

    async def test_oauth_history(self) -> None:
        """Validate the active context before switching or queuing."""
        agent, model = await self._chat_setup()
        storage = self.app.state.storage
        call = self.client.portal.call
        params = {"agent_id": agent}
        sid = self.client.post("/sessions/", json=params).json()["session_id"]
        path = f"/sessions/{sid}"
        state = call(storage.get_session, "owner", agent, sid).state

        def set_media(mime: str) -> None:
            source = Base64Source(data="YWJj", media_type=mime)
            state.context = [UserMsg("user", [DataBlock(source=source)])]
            call(storage.update_session_state, "owner", agent, sid, state)

        for mime in ("audio/wav", "video/mp4", "image/png"):
            set_media(mime)
            response = self.client.patch(
                path,
                params=params,
                json={"chat_model_config": model},
            )
            saved = call(storage.get_session, "owner", agent, sid)
            self.assertEqual(saved.state.context, state.context)
            if mime == "image/png":
                self.assertEqual(response.status_code, 200, response.text)
                continue
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(
                response.json()["detail"]["code"],
                "unsupported_media",
            )
            self.assertIsNone(saved.config.chat_model_config)

        set_media("audio/wav")
        with patch("agentscope.app._router._chat.enqueue_chat_input") as put:
            response = self.client.post(
                "/chat/",
                json={
                    **params,
                    "session_id": sid,
                    "input": UserMsg("user", "hello").model_dump(mode="json"),
                },
            )
            self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(
                response.json()["detail"]["code"],
                "unsupported_media",
            )
            put.assert_not_awaited()

    async def test_inherit_oauth_model(self) -> None:
        """A stale connection leaves a new chat awaiting model selection."""
        agent, model = await self._chat_setup()
        body = {"agent_id": agent, "chat_model_config": model}

        def inherit() -> dict:
            response = self.client.post(
                "/sessions/",
                json={**body, "inherit_chat_model": True},
            )
            self.assertEqual(response.status_code, 201, response.text)
            sid = response.json()["session_id"]
            sessions = self.client.get(
                "/sessions/",
                params={"agent_id": agent},
            ).json()["sessions"]
            return next(
                item["session"]["config"]
                for item in sessions
                if item["session"]["id"] == sid
            )

        self.assertEqual(inherit()["chat_model_config"], model)
        with patch.object(_session, "discover", side_effect=ValueError):
            self.assertEqual(
                self.client.post(f"{self.url}/logout").status_code,
                200,
            )
        for remove in (False, True):
            if remove:
                self.assertEqual(self.client.delete(self.url).status_code, 200)
            config = inherit()
            self.assertIsNone(config["chat_model_config"])
            self.assertIsNone(config["fallback_chat_model_config"])
            self.assertFalse(config["auto_select_chat_model"])
        self.assertEqual(
            self.client.post("/sessions/", json=body).status_code,
            404,
        )

    async def test_interactive_reply(self) -> None:
        """Drive a queued user message through SSE with no title request."""
        agent, config = await self._chat_setup()
        for bad in (
            {"fallback_chat_model_config": config},
            {
                "chat_model_config": {
                    **config,
                    "parameters": {"temperature": 1},
                },
            },
            {"chat_model_config": {**config, "type": "openai_credential"}},
        ):
            response = self.client.post(
                "/sessions/",
                json={"agent_id": agent, **bad},
            )
            self.assertEqual(response.status_code, 422, response.text)
        response = self.client.post(
            "/sessions/",
            json={"agent_id": agent, "chat_model_config": config},
        )
        self.assertEqual(response.status_code, 201, response.text)
        sid = response.json()["session_id"]
        wrong_role = AssistantMsg("assistant", "not user input")
        invalid = self.client.post(
            "/chat/",
            json={
                "agent_id": agent,
                "session_id": sid,
                "input": wrong_role.model_dump(mode="json"),
            },
        )
        self.assertEqual(invalid.status_code, 422, invalid.text)
        message = {
            "agent_id": agent,
            "session_id": sid,
            "input": UserMsg("user", "hello").model_dump(mode="json"),
        }
        # Another tab may disconnect after the model was selected.
        with patch.object(_session, "discover", side_effect=ValueError):
            self.assertEqual(
                self.client.post(f"{self.url}/logout").status_code,
                200,
            )
        with patch(
            "agentscope.app._router._chat.enqueue_chat_input",
            wraps=enqueue_chat_input,
        ) as put:
            denied = self.client.post("/chat/", json=message)
            self.assertEqual(denied.status_code, 401, denied.text)
            self.assertEqual(denied.json()["detail"]["code"], "login_required")
            put.assert_not_awaited()
        self.begin(self.cid)
        await self.authorize()
        await self._check_queued_reply(message, config)

    async def test_switch_after_admission(self) -> None:
        """An accepted local turn must keep the original account."""
        turns = []

        async def factory(*args: object, **kwargs: object) -> list:
            turns.append((len(args), kwargs))
            return []

        self.setup_app(local=True, owner=None, factory=factory)
        profile = "app_existing"
        store = _storage.storage(profile, create=True)
        assert store is not None
        with store.locked() as record:
            record["tokens"] = {
                "scope": _session.DIRECT,
                "access": "test",
                "refresh": None,
                "expires": time.time() + 3600,
            }
            store.save(record)
        self.cid = self.client.portal.call(
            self.app.state.storage.upsert_credential,
            "owner",
            OpenAIOAuthCredential(name="Old", profile=profile),
        )
        agent, config = self._agent_and_config()
        response = self.client.post(
            "/sessions/",
            json={"agent_id": agent, "chat_model_config": config},
        )
        self.assertEqual(response.status_code, 201, response.text)
        message = {
            "agent_id": agent,
            "session_id": response.json()["session_id"],
            "input": UserMsg("user", "hello").model_dump(mode="json"),
        }
        await self._check_queued_reply(message, config, switch=True)
        self.assertEqual(turns, [(4, {})])
        self.assertEqual(
            self.client.get("/credential/").json(),
            {"credentials": [], "total": 0},
        )

    async def _check_queued_reply(
        self,
        message: dict,
        config: dict,
        switch: bool = False,
    ) -> None:
        """Change the live selection while the original turn is queued."""
        storage = self.app.state.storage
        portal = self.client.portal
        agent = message["agent_id"]
        sid = message["session_id"]
        responses = []

        async def switch_before_dispatch(
            *args: object,
            **kwargs: object,
        ) -> dict:
            # Reconfigure after HTTP admission but before the worker runs.
            session = await storage.get_session("owner", agent, sid)
            paid = ChatModelConfig.model_validate(
                {
                    **config,
                    "type": "openai_credential",
                    "credential_id": "key",
                },
            )
            await storage.upsert_session(
                "owner",
                agent,
                session.config.model_copy(update={"chat_model_config": paid}),
                session_id=sid,
            )
            item = await enqueue_chat_input(*args, **kwargs)
            if switch:
                self.client.headers["x-user-id"] = "other"
            return item

        async def send(request: httpx.Request, **_: object) -> httpx.Response:
            responses.append(str(request.url))
            reply = _events(_TEXT, _completed())
            reply.request = request
            return reply

        with (
            patch(
                "agentscope.app._router._chat.enqueue_chat_input",
                side_effect=switch_before_dispatch,
            ),
            patch(
                "agentscope.app._service._chat.get_model",
            ) as ordinary_model,
            patch.object(
                httpx.AsyncClient,
                "send",
                new=AsyncMock(side_effect=send),
            ),
            patch.object(
                OpenAIOAuthCredential,
                "fetch_models",
                return_value=[OAuthModel("selected", "Test", None)],
            ),
        ):
            response = self.client.post("/chat/", json=message)
            self.assertEqual(response.status_code, 200, response.text)
            for _ in range(150):
                messages, _ = portal.call(storage.list_messages, "owner", sid)
                if len(messages) >= 2:
                    break
                await asyncio.sleep(0.02)
            self.assertEqual(
                [m.get_text_content() for m in messages],
                ["hello", "done"],
            )
            ordinary_model.assert_not_called()
            self.assertEqual(
                responses,
                ["https://api.openai.com/v1/responses"],
            )
