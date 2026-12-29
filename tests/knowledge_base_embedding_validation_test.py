# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Write-time validation for knowledge-base embedding model configs."""
from fastapi.testclient import TestClient

from knowledge_base_test_support import KnowledgeBaseAppTestCase

from agentscope.credential import AnthropicCredential


class KnowledgeBaseEmbeddingValidationTest(KnowledgeBaseAppTestCase):
    """Reject unusable embedding configs before creating a knowledge base."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        async with self._app.state.storage as storage:
            await storage.upsert_credential(
                "user-1",
                AnthropicCredential(
                    id="cred-anth",
                    name="Anthropic",
                    api_key="sk-ant-test",
                ),
            )

    def _embedding_body(
        self,
        *,
        provider: str,
        credential_id: str,
    ) -> dict:
        """Build a create request with the selected embedding config."""
        return {
            "name": "new-kb",
            "embedding_model_config": {
                "type": provider,
                "credential_id": credential_id,
                "model": "text-embedding-3-small",
                "dimensions": 8,
            },
        }

    def test_invalid_embedding_configs_are_rejected_before_persisting(
        self,
    ) -> None:
        """Reject unknown, mismatched, unsupported and missing configs."""
        cases = [
            ("unknown_credential", "cred-1", 400, "not found"),
            ("openai_credential", "cred-anth", 400, "does not match"),
            ("anthropic_credential", "cred-anth", 400, "does not support"),
            ("openai_credential", "missing", 404, "not found"),
        ]
        with TestClient(self._app, headers={"X-User-ID": "user-1"}) as client:
            for provider, credential_id, expected_status, message in cases:
                with self.subTest(
                    provider=provider,
                    credential_id=credential_id,
                ):
                    response = client.post(
                        "/knowledge_bases/",
                        json=self._embedding_body(
                            provider=provider,
                            credential_id=credential_id,
                        ),
                    )
                    self.assertEqual(
                        response.status_code,
                        expected_status,
                        response.text,
                    )
                    self.assertIn(message, response.json()["detail"].lower())
            records = client.portal.call(
                self._app.state.storage.list_knowledge_bases,
                "user-1",
            )
            self.assertEqual(len(records), 1)

    def test_valid_embedding_config_still_creates_knowledge_base(self) -> None:
        """The owner's matching credential remains accepted."""
        with TestClient(self._app, headers={"X-User-ID": "user-1"}) as client:
            response = client.post(
                "/knowledge_bases/",
                json=self._embedding_body(
                    provider="openai_credential",
                    credential_id="cred-1",
                ),
            )
            self.assertEqual(response.status_code, 201, response.text)
            kb_id = response.json()["knowledge_base_id"]
            records = client.portal.call(
                self._app.state.storage.list_knowledge_bases,
                "user-1",
            )
            self.assertEqual(len(records), 2)
            created = next(record for record in records if record.id == kb_id)
            self.assertEqual(
                created.data.embedding_model_config.credential_id,
                "cred-1",
            )
