# -*- coding: utf-8 -*-
"""Model router tests for remote OpenAI-compatible discovery."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agentscope.app._router._model import model_router
from agentscope.app.deps import (
    get_current_user_id,
    get_resource_access_service,
)


class RemoteModelRouterTest(TestCase):
    """Exercise ``GET /model/remote`` with mocked credentials and SDK."""

    def setUp(self) -> None:
        """Mount the model router with dependency overrides."""
        app = FastAPI()
        app.include_router(model_router)
        self.access = SimpleNamespace(
            resolve_credential=AsyncMock(
                return_value=SimpleNamespace(
                    data={
                        "type": "openai_credential",
                        "api_key": "sk-test",
                        "base_url": "http://gateway/v1",
                    },
                ),
            ),
        )
        app.dependency_overrides[get_current_user_id] = lambda: "alice"
        app.dependency_overrides[
            get_resource_access_service
        ] = lambda: self.access
        self.client = self.enterContext(TestClient(app))

    def test_lists_unique_remote_model_ids(self) -> None:
        """Query the credential endpoint and return deduplicated cards."""
        with patch("openai.AsyncOpenAI") as client_cls:
            sdk = client_cls.return_value
            sdk.models.list = AsyncMock(
                return_value=SimpleNamespace(
                    data=[
                        SimpleNamespace(id="z-model"),
                        SimpleNamespace(id="a-model"),
                        SimpleNamespace(id="a-model"),
                    ],
                ),
            )
            sdk.close = AsyncMock()

            response = self.client.get(
                "/model/remote",
                params={"credential_id": "cred-1"},
            )

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["total"], 2)
        self.assertEqual(
            [model["name"] for model in body["models"]],
            ["a-model", "z-model"],
        )
        self.assertTrue(
            all(
                model["model_class"] == "openai_chat"
                and model["label"] == model["name"]
                for model in body["models"]
            ),
        )
        client_cls.assert_called_once_with(
            api_key="sk-test",
            base_url="http://gateway/v1",
            organization=None,
            timeout=10.0,
            max_retries=0,
        )
        sdk.close.assert_awaited_once()
        self.access.resolve_credential.assert_awaited_once_with(
            "alice",
            "cred-1",
        )

    def test_rejects_credential_without_base_url(self) -> None:
        """Refuse to probe a credential that has no custom endpoint."""
        self.access.resolve_credential.return_value = SimpleNamespace(
            data={
                "type": "openai_credential",
                "api_key": "sk-test",
            },
        )

        with patch("openai.AsyncOpenAI") as client_cls:
            response = self.client.get(
                "/model/remote",
                params={"credential_id": "cred-1"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json(),
            {"detail": "Credential is not an OpenAI-compatible endpoint."},
        )
        client_cls.assert_not_called()

    def test_returns_bad_gateway_when_endpoint_fails(self) -> None:
        """Surface upstream discovery failures as 502."""
        with patch("openai.AsyncOpenAI") as client_cls:
            sdk = client_cls.return_value
            sdk.models.list = AsyncMock(side_effect=RuntimeError("boom"))
            sdk.close = AsyncMock()

            response = self.client.get(
                "/model/remote",
                params={"credential_id": "cred-1"},
            )

        self.assertEqual(response.status_code, 502)
        self.assertIn(
            "Failed to fetch models from endpoint",
            response.json()["detail"],
        )
        sdk.close.assert_awaited_once()
