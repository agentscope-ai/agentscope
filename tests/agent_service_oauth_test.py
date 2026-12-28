# -*- coding: utf-8 -*-
"""Check the desktop example without starting a server or browser."""
import asyncio
import os
import runpy
from collections.abc import AsyncGenerator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock, patch

from agentscope.app import OpenAIOAuthConfig
from agentscope.credential import OpenAICredential, OpenAIOAuthCredential
from agentscope.message import UserMsg
from agentscope.tool import LocalBackend


class ExampleOAuthTest(IsolatedAsyncioTestCase):
    """Exercise the actual example configuration and memory factory."""

    def setUp(self) -> None:
        self.enterContext(patch.dict(os.environ))
        for key in list(os.environ):
            if key.startswith("AGENTSCOPE_OPENAI_OAUTH_"):
                del os.environ[key]
        root = Path(__file__).resolve().parents[1]
        self.example = runpy.run_path(
            str(root / "examples" / "agent_service" / "main.py"),
        )

    def test_local_defaults(self) -> None:
        """Only the example opts into switchable desktop profiles."""
        configure = self.example["oauth_config"]
        self.assertEqual(
            self.example["oauth"],
            OpenAIOAuthConfig("local_browser", None, "http://localhost:5173"),
        )
        self.assertIsNone(configure("disabled"))
        os.environ["AGENTSCOPE_OPENAI_OAUTH_OWNER"] = "old"
        origin = "http://127.0.0.1:5174"
        os.environ["AGENTSCOPE_OPENAI_OAUTH_ORIGIN"] = origin
        with self.assertWarnsRegex(UserWarning, "ignore"):
            self.assertEqual(
                configure("local_browser"),
                OpenAIOAuthConfig("local_browser", None, origin),
            )
        with self.assertRaises(ValueError):
            configure("unknown")

    def test_missing_dependencies(self) -> None:
        """Only automatic detection may fall back to normal API keys."""
        self.assertTrue(OpenAIOAuthCredential.is_available())
        missing = ImportError("optional module missing")
        missing.__cause__ = ModuleNotFoundError("keyring")
        with patch(
            "agentscope.credential._openai_oauth._credential._runtime",
            side_effect=missing,
        ):
            configure = self.example["oauth_config"]
            with self.assertWarnsRegex(UserWarning, "model-openai-oauth"):
                self.assertIsNone(configure(None))
            with self.assertRaises(ImportError):
                configure("local_browser")

    def test_gateway(self) -> None:
        """Require the original single-owner gateway configuration."""
        configure = self.example["oauth_config"]
        with self.assertRaises(KeyError):
            configure("manual_callback")
        os.environ["AGENTSCOPE_OPENAI_OAUTH_OWNER"] = "owner"
        os.environ["AGENTSCOPE_OPENAI_OAUTH_ORIGIN"] = "https://app.example"
        os.environ["AGENTSCOPE_GATEWAY_SECRET"] = "g" * 40
        self.assertEqual(
            configure("manual_callback"),
            OpenAIOAuthConfig(
                "manual_callback",
                "owner",
                "https://app.example",
                "g" * 40,
            ),
        )

    async def test_retrieval_per_turn(self) -> None:
        """Normal models retain memory retrieval when OAuth is installed."""
        factory = self.example["longterm_memory_factory"]
        directory = TemporaryDirectory()  # pylint: disable=consider-using-with
        workspace = Mock(workdir=self.enterContext(directory))
        workspace.get_backend.return_value = LocalBackend()
        (memory,) = await factory("u", "a", "s", workspace)
        agent = Mock()
        message = UserMsg("user", "hello")

        async def reply(inputs: UserMsg) -> AsyncGenerator:
            await asyncio.sleep(0)
            yield inputs.get_text_content()

        key = OpenAICredential(api_key="test")
        plan = OpenAIOAuthCredential()
        for credential, calls in ((key, 1), (plan, 0), (key, 1)):
            agent.model.credential = credential
            with patch.object(memory, "_retrieve_relevant_files") as lookup:
                stream = memory.on_reply(agent, {"inputs": message}, reply)
                self.assertEqual([item async for item in stream], ["hello"])
                self.assertEqual(lookup.await_count, calls)
