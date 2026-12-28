# -*- coding: utf-8 -*-
"""Channel routes must map service 404s to HTTP errors, not 500s.

When two concurrent requests target the same channel, both can pass the
route-level ownership check before the first one deletes the channel.
The service then raises a 404 ``ChannelError`` for the second request
(#4114); the routes convert it the same way ``update_channel`` does,
instead of letting it surface as an unhandled 500.
"""
from datetime import datetime
from types import SimpleNamespace
from typing import Any
from unittest import TestCase

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from agentscope.app._router._channel import channel_router
from agentscope.app.channel._errors import ChannelError
from agentscope.app.deps import (
    get_channel_service,
    get_channel_type_registry,
    get_credential_binding_service,
    get_current_user_id,
    get_resource_access_service,
    get_storage,
)
from agentscope.app.storage import (
    ChannelBinding,
    ChannelRecord,
    RoutingConfig,
    SessionSettings,
)

_USER = "u1"


class _OwnedStorage:
    """Storage where the route-level ownership check passes."""

    async def get_channel(self, channel_id: str) -> object:
        """Return a record owned by the test user."""
        _ = channel_id
        return SimpleNamespace(user_id=_USER)

    async def get_credential(self, user_id: str, credential_id: str) -> None:
        """Return no stored credential for the OAuth guard."""
        _ = user_id, credential_id
        return None


class _LostRaceService:
    """Service stub where a concurrent delete already won."""

    async def delete(self, channel_id: str) -> None:
        """Report the channel as deleted by the other request."""
        raise ChannelError(f"Channel '{channel_id}' not found.", 404)

    async def set_enabled(self, channel_id: str, enabled: bool) -> None:
        """Report the channel as deleted by the other request."""
        _ = enabled
        raise ChannelError(f"Channel '{channel_id}' not found.", 404)


class _QuietService:
    """Service stub where the requested action succeeds."""

    async def delete(self, channel_id: str) -> None:
        """Accept the deletion."""

    async def set_enabled(self, channel_id: str, enabled: bool) -> None:
        """Accept the state change."""


_CHAT_MODEL = {
    "type": "deepseek",
    "credential_id": "cred-1",
    "model": "deepseek-chat",
    "parameters": {},
}


class _ChatAccess:
    """Resolve the one chat-capable credential a channel may name."""

    async def resolve_credential(
        self,
        user_id: str,
        credential_id: str,
    ) -> SimpleNamespace:
        """Resolve ``cred-1``, or answer 404."""
        _ = user_id
        if credential_id != "cred-1":
            raise HTTPException(
                404,
                f"Credential {credential_id!r} not found.",
            )
        return SimpleNamespace(
            data={"type": "deepseek_credential", "api_key": "test"},
        )


class _Registry:
    """Registry stub answering a fixed bot id for response projection."""

    def extract_platform_bot_id(
        self,
        channel_type: str,
        credentials: dict,
    ) -> str:
        """Return a fixed display-only bot id."""
        _ = channel_type, credentials
        return "bot-1"


def _record() -> ChannelRecord:
    """Build the minimal channel record the routes project."""
    now = datetime.now()
    return ChannelRecord(
        id="c1",
        channel_type="fake",
        user_id=_USER,
        credentials={"bot_id": "bot-1"},
        routing=RoutingConfig(
            bindings=[ChannelBinding(match_value="*", agent_id="a")],
        ),
        session=SessionSettings(chat_model_config={"type": "x"}),
        created_at=now,
        updated_at=now,
    )


class _RecordingService:
    """Service stub that records any write that reaches it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def create(self, **kwargs: Any) -> ChannelRecord:
        """Record the create and return a minimal record."""
        self.calls.append("create")
        _ = kwargs
        return _record()

    async def update(
        self,
        channel_id: str,
        updates: dict,
    ) -> ChannelRecord:
        """Record the update and return a minimal record."""
        self.calls.append("update")
        _ = channel_id, updates
        return _record()


def _client(service: object) -> TestClient:
    """Build an app around the channel router and the given service."""
    app = FastAPI()
    app.include_router(channel_router)
    app.dependency_overrides[get_storage] = _OwnedStorage
    app.dependency_overrides[get_channel_service] = lambda: service
    app.dependency_overrides[get_current_user_id] = lambda: _USER
    app.dependency_overrides[get_channel_type_registry] = _Registry
    app.dependency_overrides[get_credential_binding_service] = lambda: None
    app.dependency_overrides[get_resource_access_service] = _ChatAccess
    return TestClient(app)


class LostRaceTest(TestCase):
    """A lost race must surface as 404, not an unhandled error."""

    def test_second_delete_returns_404(self) -> None:
        """A delete overlapping another delete maps the error to 404."""
        response = _client(_LostRaceService()).delete("/channels/c1")

        self.assertEqual(response.status_code, 404)

    def test_enable_after_delete_returns_404(self) -> None:
        """Enabling a just-deleted channel maps the error to 404."""
        response = _client(_LostRaceService()).post("/channels/c1/enable")

        self.assertEqual(response.status_code, 404)

    def test_disable_after_delete_returns_404(self) -> None:
        """Disabling a just-deleted channel maps the error to 404."""
        response = _client(_LostRaceService()).post("/channels/c1/disable")

        self.assertEqual(response.status_code, 404)

    def test_delete_success_keeps_204(self) -> None:
        """The happy path still answers 204 with no content."""
        response = _client(_QuietService()).delete("/channels/c1")

        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.content, b"")


class ChannelModelConfigTest(TestCase):
    """Channel writes validate their derived-session model config."""

    def _post(
        self,
        service: _RecordingService,
        config: dict,
    ) -> Any:
        """POST a channel whose session uses ``config``."""
        return _client(service).post(
            "/channels/",
            json={
                "channel_type": "fake",
                "credentials": {"bot_id": "bot-1"},
                "routing": {
                    "bindings": [
                        {"match_value": "*", "agent_id": "a"},
                    ],
                },
                "session": {"chat_model_config": config},
            },
        )

    def _patch(
        self,
        service: _RecordingService,
        session: dict,
    ) -> Any:
        """PATCH a channel's session settings."""
        return _client(service).patch(
            "/channels/c1",
            json={"session": session},
        )

    def test_create_rejects_unusable_chat_model_config(self) -> None:
        """Bad configs are refused before the service writes."""
        cases: list[tuple[dict[str, Any], int]] = [
            ({"type": "deepseek"}, 422),
            (
                {
                    "type": "deepseek",
                    "credential_id": "missing",
                    "model": "deepseek-chat",
                    "parameters": {},
                },
                404,
            ),
            (
                {
                    "type": "deepseek",
                    "credential_id": "cred-1",
                    "model": "deepseek-chat",
                    "model_class": "openai_chat",
                    "parameters": {},
                },
                400,
            ),
            (
                {
                    "type": "deepseek",
                    "credential_id": "cred-1",
                    "model": "deepseek-chat",
                    "parameters": {"temperature": 99},
                },
                400,
            ),
        ]
        for config, expected in cases:
            with self.subTest(config=config):
                service = _RecordingService()
                response = self._post(service, config)
                self.assertEqual(
                    response.status_code,
                    expected,
                    response.text,
                )
                self.assertEqual(service.calls, [])

    def test_patch_rejects_unusable_chat_model_config(self) -> None:
        """Bad session patches are refused before the service writes."""
        cases: list[tuple[dict[str, Any], int]] = [
            ({"chat_model_config": {"type": "deepseek"}}, 422),
            (
                {
                    "chat_model_config": _CHAT_MODEL,
                    "fallback_chat_model_config": {
                        "type": "deepseek",
                        "credential_id": "missing",
                        "model": "deepseek-chat",
                        "parameters": {},
                    },
                },
                404,
            ),
            (
                {
                    "chat_model_config": {
                        **_CHAT_MODEL,
                        "parameters": {"temperature": 99},
                    },
                },
                400,
            ),
        ]
        for session, expected in cases:
            with self.subTest(session=session):
                service = _RecordingService()
                response = self._patch(service, session)
                self.assertEqual(
                    response.status_code,
                    expected,
                    response.text,
                )
                self.assertEqual(service.calls, [])
