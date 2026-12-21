# -*- coding: utf-8 -*-
"""Tests for blank environment variable handling in config loading."""
import importlib
import io
import os
import sys
from types import ModuleType
from unittest import SkipTest, TestCase, mock

from agentscope._utils._common import _get_env


def _import_or_skip(module_name: str) -> ModuleType:
    """Import a caller module, skipping when optional deps are absent."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise SkipTest(f"{module_name} unavailable: {exc}") from exc


class GetEnvTest(TestCase):
    """Empty/whitespace env vars must behave like unset variables."""

    def test_unset_returns_default(self) -> None:
        """A missing variable falls back to the default."""
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(_get_env("AGENTSCOPE_TEST_VAR"))
            self.assertEqual(
                _get_env("AGENTSCOPE_TEST_VAR", "fallback"),
                "fallback",
            )

    def test_empty_returns_default(self) -> None:
        """An empty-string variable does not override the default."""
        with mock.patch.dict(
            os.environ,
            {"AGENTSCOPE_TEST_VAR": ""},
            clear=True,
        ):
            self.assertIsNone(_get_env("AGENTSCOPE_TEST_VAR"))
            self.assertEqual(
                _get_env("AGENTSCOPE_TEST_VAR", "fallback"),
                "fallback",
            )

    def test_whitespace_only_returns_default(self) -> None:
        """A whitespace-only variable does not override the default."""
        with mock.patch.dict(
            os.environ,
            {"AGENTSCOPE_TEST_VAR": "  \t "},
            clear=True,
        ):
            self.assertIsNone(_get_env("AGENTSCOPE_TEST_VAR"))
            self.assertEqual(
                _get_env("AGENTSCOPE_TEST_VAR", "fallback"),
                "fallback",
            )

    def test_set_value_is_returned_stripped(self) -> None:
        """A real value wins over the default, stripped of padding."""
        with mock.patch.dict(
            os.environ,
            {"AGENTSCOPE_TEST_VAR": "  configured  "},
            clear=True,
        ):
            self.assertEqual(
                _get_env("AGENTSCOPE_TEST_VAR", "fallback"),
                "configured",
            )

    def test_empty_llm_env_keeps_reme_defaults(self) -> None:
        """Blank LLM_* vars must not blank out the ReMe LLM config."""
        config = _import_or_skip(
            "agentscope.middleware._longterm_memory._reme._config",
        )
        with mock.patch.dict(
            os.environ,
            {
                "LLM_BACKEND": "",
                "LLM_MODEL_NAME": "   ",
                "LLM_API_KEY": "   ",
                "LLM_BASE_URL": "  https://example.com/v1  ",
            },
            clear=True,
        ):
            llm = config._memory_components(None)["as_llm"]["default"]
        self.assertEqual(llm["backend"], "openai")
        self.assertEqual(llm["model"], "qwen3.7-plus")
        self.assertEqual(llm["credential"]["api_key"], "")
        self.assertEqual(
            llm["credential"]["base_url"],
            "https://example.com/v1",
        )

    def test_blank_ice_servers_env_returns_empty_list(self) -> None:
        """Blank ICE servers env must not fail JSON parsing."""
        app = _import_or_skip("agentscope.app._app")
        for value in ("", "   "):
            with self.subTest(value=repr(value)):
                with mock.patch.dict(
                    os.environ,
                    {"AGENTSCOPE_REALTIME_ICE_SERVERS": value},
                    clear=True,
                ):
                    self.assertEqual(
                        app._load_realtime_ice_servers(None),
                        [],
                    )

    def test_ice_servers_env_json_is_parsed(self) -> None:
        """A valid ICE servers JSON value still parses correctly."""
        app = _import_or_skip("agentscope.app._app")
        with mock.patch.dict(
            os.environ,
            {
                "AGENTSCOPE_REALTIME_ICE_SERVERS": (
                    ' [{"urls": "stun:stun.example.com:3478"}] '
                ),
            },
            clear=True,
        ):
            self.assertEqual(
                app._load_realtime_ice_servers(None),
                [{"urls": "stun:stun.example.com:3478"}],
            )

    def test_blank_openai_env_voice_cloning_fallbacks(self) -> None:
        """Blank OPENAI_* vars fall back and emit no blank headers."""
        client_module = _import_or_skip(
            "agentscope.tts._openai._voice_cloning_client",
        )
        credential_module = _import_or_skip(
            "agentscope.credential",
        )
        client = client_module.OpenAIVoiceCloningClient(
            credential_module.OpenAICredential(api_key="sk-test"),
        )
        with mock.patch.dict(
            os.environ,
            {
                "OPENAI_BASE_URL": "  ",
                "OPENAI_ORG_ID": " ",
                "OPENAI_PROJECT_ID": "  ",
            },
            clear=True,
        ):
            # pylint: disable-next=protected-access
            base_url, headers = client._request_config()
        self.assertEqual(base_url, "https://api.openai.com/v1")
        self.assertEqual(set(headers), {"Authorization"})

    def test_blank_worker_bootstrap_reports_required(self) -> None:
        """Blank bootstrap env reports missing config, not bad format."""
        worker_main = _import_or_skip(
            "agentscope.app.rag.index_worker.__main__",
        )
        stderr = io.StringIO()
        with mock.patch.dict(
            os.environ,
            {"AGENTSCOPE_WORKER_BOOTSTRAP": "   "},
            clear=True,
        ):
            with mock.patch.object(sys, "stderr", stderr):
                with self.assertRaises(SystemExit) as ctx:
                    worker_main.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("is required", stderr.getvalue())
