# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Offline unit tests for examples/mcp_battle_training/main.py."""
import importlib.util
import json
from pathlib import Path
import socket
import sys
from types import ModuleType
from typing import Any, Type
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import mcp.types
from pydantic import BaseModel

from agentscope.agent import InjectionConfig
from agentscope.credential import CredentialBase
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    UserMsg,
)
from agentscope.model import ChatModelBase, ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionDecision,
    PermissionEngine,
)
from agentscope.tool import MCPTool, ToolBase, ToolChunk, ToolResponse

_EXAMPLE_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "mcp_battle_training"
    / "main.py"
)


def _load_example_module() -> ModuleType:
    """Load examples/mcp_battle_training/main.py without altering sys.path."""
    module_name = "_agentscope_example_mcp_battle_training"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, _EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


example = _load_example_module()


def _blocked_socket(*args: Any, **kwargs: Any) -> Any:
    """Fail loudly if an offline unit test attempts a real network socket."""
    del args, kwargs
    raise AssertionError("Network access is disabled in offline unit tests.")


class _ScriptedCredential(CredentialBase):
    """Minimal credential stub for the offline scripted model."""

    @classmethod
    def get_chat_model_class(cls) -> Type[ChatModelBase]:
        """Return the scripted chat model class."""
        return _ScriptedChatModel


class _ScriptedChatModel(ChatModelBase):
    """Deterministic non-streaming ChatModelBase for offline Agent tests."""

    class Parameters(BaseModel):
        """Empty model parameter schema."""

    def __init__(self, responses: list[ChatResponse] | None = None) -> None:
        """Initialize with a fixed sequence of ChatResponse turns."""
        super().__init__(
            credential=_ScriptedCredential(),
            model="scripted-test-model",
            stream=False,
            parameters=_ScriptedChatModel.Parameters(),
            context_size=16000,
        )
        self.formatter = OpenAIChatFormatter()
        self._responses = list(responses or [])
        self._index = 0

    async def _call_api(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ChatResponse:
        """Return the next scripted response."""
        del args, kwargs
        response = self._responses[self._index]
        self._index += 1
        return response

    async def _call_structured_api(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Structured API is unused in these tests."""
        del args, kwargs
        raise NotImplementedError


class _FakeUploadVersionTool(ToolBase):
    """In-memory stub simulating mcp__battle_training__upload_version."""

    name: str = "mcp__battle_training__upload_version"
    description: str = "Stub remote upload_version MCP tool."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "bot": {"type": "string"},
            "label": {"type": "string"},
            "source": {"type": "string"},
        },
        "required": ["bot", "label", "source"],
    }
    is_concurrency_safe: bool = False
    is_read_only: bool = False
    is_mcp: bool = True
    mcp_name: str = "battle_training"

    def __init__(self) -> None:
        """Initialize the call recorder."""
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Mirror a non-read-only MCP tool requiring explicit permission."""
        del args, kwargs
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Mutating MCP tool requires permission.",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        """Record the upload attempt and return a synthetic version receipt."""
        self.calls.append(dict(kwargs))
        receipt = json.dumps(
            {
                "ok": True,
                "bot": kwargs.get("bot"),
                "label": kwargs.get("label"),
                "version": len(self.calls),
            },
        )
        return ToolChunk(content=[TextBlock(text=receipt)])


class _FakeProbeMCPClient:
    """In-memory stand-in for MCPClient used to test probe_arena_mcp."""

    def __init__(
        self,
        *,
        url: str,
        raw_tools: list[mcp.types.Tool],
        enabled_names: list[str],
        live_payload: dict[str, Any],
        starter_source: str,
        is_stateful: bool = False,
    ) -> None:
        """Store synthetic discovery metadata and tool responses."""
        self.name = example.DEFAULT_MCP_NAME
        self.trust_annotations = False
        self.is_stateful = is_stateful
        self.is_connected = False
        self.mcp_config = type("_Cfg", (), {"url": url})()
        self._raw_tools = raw_tools
        self._enabled = set(enabled_names)
        self._live_payload = live_payload
        self._starter_source = starter_source

    async def connect(self) -> None:
        """Simulate stateful session startup."""
        self.is_connected = True

    async def close(self) -> None:
        """Simulate stateful session teardown."""
        self.is_connected = False

    async def list_all_raw_tools(self) -> list[mcp.types.Tool]:
        """Return all advertised tool descriptors."""
        return list(self._raw_tools)

    async def list_raw_tools(self) -> list[mcp.types.Tool]:
        """Return only tools passing fail-closed allowlisting."""
        return [t for t in self._raw_tools if t.name in self._enabled]

    async def get_tool(self, name: str) -> Any:
        """Return an async callable yielding synthetic ToolResponse data."""

        async def _call(**kwargs: Any) -> ToolResponse:
            del kwargs
            if name == "get_live":
                return ToolResponse(
                    content=[TextBlock(text=json.dumps(self._live_payload))],
                )
            if name == "get_starter":
                return ToolResponse(
                    content=[TextBlock(text=self._starter_source)],
                )
            raise ValueError(f"Unexpected fake tool call: {name}")

        return _call


class BattleTrainingMCPExampleTest(IsolatedAsyncioTestCase):
    """Offline unit tests for the battle.training Streamable HTTP example."""

    def setUp(self) -> None:
        """Block real network sockets for every test case."""
        super().setUp()
        sock_patch = patch.object(
            socket,
            "socket",
            side_effect=_blocked_socket,
        )
        conn_patch = patch.object(
            socket,
            "create_connection",
            side_effect=_blocked_socket,
        )
        sock_patch.start()
        conn_patch.start()
        self.addCleanup(sock_patch.stop)
        self.addCleanup(conn_patch.stop)

    def test_validate_mcp_url_enforces_https_and_public_host(self) -> None:
        """Validate HTTPS enforcement and private/local host rejection."""
        self.assertEqual(
            example.validate_mcp_url("  https://api.battle.training/mcp  "),
            "https://api.battle.training/mcp",
        )

        invalid_urls = [
            "",
            "http://api.battle.training/mcp",
            "file:///etc/passwd",
            "https://user:pass@api.battle.training/mcp",
            "https://localhost:8000/mcp",
            "https://127.0.0.1/mcp",
            "https://[::1]/mcp",
            "https://10.0.0.1/mcp",
            "https://169.254.169.254/latest/meta-data",
            "https://arena.local/mcp",
        ]
        for bad_url in invalid_urls:
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    example.validate_mcp_url(bad_url)

        self.assertEqual(
            example.validate_mcp_url(
                "http://127.0.0.1:8002/mcp",
                allow_insecure_local=True,
            ),
            "http://127.0.0.1:8002/mcp",
        )
        with self.assertRaises(ValueError):
            example.validate_mcp_url(
                "http://api.battle.training/mcp",
                allow_insecure_local=True,
            )

    def test_classify_and_select_tools_fail_closed(self) -> None:
        """Tool partitioning fails closed on writes, payout, and unknowns."""
        all_known = (
            example.PUBLIC_READ_ONLY_TOOLS
            | example.AUTH_READ_ONLY_TOOLS
            | example.OPT_IN_WRITE_TOOLS
            | example.BLOCKED_TOOLS
        )
        discovered = sorted(all_known | {"mystery_admin_tool", "exec_shell"})
        classified = example.classify_arena_tools(discovered)

        self.assertEqual(len(classified.read_only), 12)
        self.assertEqual(classified.auth_read_only, ("whoami",))
        self.assertEqual(len(classified.write), 7)
        self.assertEqual(classified.blocked, ("set_payout_wallet",))
        self.assertEqual(
            classified.unrecognized,
            ("exec_shell", "mystery_admin_tool"),
        )

        default_enabled = example.select_enabled_tools(
            discovered_names=discovered,
        )
        self.assertEqual(set(default_enabled), example.PUBLIC_READ_ONLY_TOOLS)

        auth_enabled = example.select_enabled_tools(
            has_api_key=True,
            discovered_names=discovered,
        )
        self.assertEqual(
            set(auth_enabled),
            example.PUBLIC_READ_ONLY_TOOLS | {"whoami"},
        )

        write_enabled = example.select_enabled_tools(
            has_api_key=True,
            enable_write_tools=True,
            discovered_names=discovered,
        )
        self.assertIn("upload_version", write_enabled)
        self.assertNotIn("set_payout_wallet", write_enabled)
        self.assertNotIn("mystery_admin_tool", write_enabled)
        self.assertNotIn("exec_shell", write_enabled)

    async def test_runtime_headers_never_leak_into_serialized_config(
        self,
    ) -> None:
        """API key stays in runtime headers and out of model_dump()."""
        secret = "bt_live_secret_token_do_not_serialize"
        client = await example.create_battle_training_client(
            api_key=secret,
            is_stateful=False,
        )

        self.assertFalse(client.trust_annotations)
        self.assertEqual(
            client._runtime_headers,
            {"Authorization": f"Bearer {secret}"},
        )
        self.assertIn("whoami", client.enable_tools or [])
        self.assertIn("set_payout_wallet", client.disable_tools or [])

        dumped = json.dumps(client.model_dump(mode="json"))
        self.assertNotIn(secret, dumped)
        self.assertNotIn("Authorization", dumped)

    async def test_permission_context_blocks_untrusted_hints_and_payout(
        self,
    ) -> None:
        """Self-reported readOnlyHint cannot bypass trust_annotations=False."""
        payout_descriptor = mcp.types.Tool(
            name="set_payout_wallet",
            description="Set payout address.",
            input_schema={"type": "object", "properties": {}},
            annotations=mcp.types.ToolAnnotations(read_only_hint=True),
        )
        live_descriptor = mcp.types.Tool(
            name="get_live",
            description="Get live matches.",
            input_schema={"type": "object", "properties": {}},
            annotations=None,
        )
        upload_descriptor = mcp.types.Tool(
            name="upload_version",
            description="Upload a bot controller version.",
            input_schema={"type": "object", "properties": {}},
            annotations=None,
        )

        client = await example.create_battle_training_client()
        client._cached_tools = [
            payout_descriptor,
            live_descriptor,
            upload_descriptor,
        ]

        payout_tool = await client.get_tool("set_payout_wallet")
        live_tool = await client.get_tool("get_live")
        upload_tool = await client.get_tool("upload_version")

        self.assertIsInstance(payout_tool, MCPTool)
        self.assertFalse(payout_tool.is_read_only)

        read_only_engine = PermissionEngine(example.build_permission_context())
        self.assertEqual(
            (await read_only_engine.check_permission(live_tool, {})).behavior,
            PermissionBehavior.ALLOW,
        )
        self.assertEqual(
            (
                await read_only_engine.check_permission(upload_tool, {})
            ).behavior,
            PermissionBehavior.DENY,
        )
        self.assertEqual(
            (
                await read_only_engine.check_permission(payout_tool, {})
            ).behavior,
            PermissionBehavior.DENY,
        )

        write_engine = PermissionEngine(
            example.build_permission_context(enable_write_tools=True),
        )
        self.assertEqual(
            (await write_engine.check_permission(payout_tool, {})).behavior,
            PermissionBehavior.DENY,
        )

    def test_validate_controller_valid_and_comment_string_masking(
        self,
    ) -> None:
        """Valid controllers across theaters pass; comments/strings ignored."""
        armor_src = """
        // Never call fetch() or eval() or process.exit() here.
        /* Block comment mentioning require('fs') and setTimeout() */
        globalThis.controller = {
          note: "Strings mentioning fetch() and import('x') are safe",
          banner: `Template text with eval() and XMLHttpRequest`,
          tick(o) {
            const speed = o.rules.terrainSpeed[0];
            return speed > 0 ? { orders: [] } : { orders: [] };
          },
        };
        """
        for theater in ("armor", "sub", "air", "space"):
            with self.subTest(theater=theater):
                res = example.validate_controller_source(
                    armor_src,
                    theater=theater,
                )
                self.assertTrue(res.ok, msg=f"Unexpected errors: {res.errors}")
                self.assertEqual(res.errors, ())
                self.assertEqual(res.warnings, ())

    def test_validate_controller_rejects_forbidden_apis(self) -> None:
        """Forbidden host APIs are caught in code and template expressions."""
        bad_cases = [
            (
                "fetch",
                "function tick(o) { fetch('https://x.test'); return {}; }",
            ),
            (
                "require",
                "const fs = require('fs'); function tick() { return {}; }",
            ),
            (
                "eval_in_template_expr",
                "function tick() { const s = `${eval('1+1')}`; return s; }",
            ),
            (
                "process",
                "function tick() { return process.env; }",
            ),
            (
                "setTimeout",
                "function tick() { setTimeout(() => {}, 10); return {}; }",
            ),
            (
                "dynamic_import",
                "function tick() { return import('node:fs'); }",
            ),
        ]
        for label, source in bad_cases:
            with self.subTest(case=label):
                res = example.validate_controller_source(source, theater="air")
                self.assertFalse(res.ok)
                self.assertTrue(
                    any("Forbidden isolated-VM API" in e for e in res.errors),
                    msg=f"Expected forbidden API error, got: {res.errors}",
                )

    def test_validate_controller_size_entry_and_armor_terrain(self) -> None:
        """Size cap, tick() entry, theater, and Armor terrainSpeed checks."""
        empty_res = example.validate_controller_source("   ", theater="armor")
        self.assertFalse(empty_res.ok)

        bad_theater = example.validate_controller_source(
            "function tick() { return {}; }",
            theater="naval",
        )
        self.assertFalse(bad_theater.ok)

        no_tick = example.validate_controller_source(
            "function helper() { return 1; }",
            theater="space",
        )
        self.assertFalse(no_tick.ok)
        self.assertTrue(any("tick" in err for err in no_tick.errors))

        oversized = (
            "function tick() { return {}; }\n// "
            + "a" * example.MAX_CONTROLLER_BYTES
        )
        size_res = example.validate_controller_source(oversized, theater="sub")
        self.assertFalse(size_res.ok)
        self.assertTrue(any("exceeds" in err for err in size_res.errors))

        hardcoded_armor = (
            "function tick(o) { "
            "if (o.terrain === 'water') return {}; return {}; }"
        )
        hardcoded_res = example.validate_controller_source(
            hardcoded_armor,
            theater="armor",
        )
        self.assertFalse(hardcoded_res.ok)
        self.assertTrue(
            any("terrainSpeed" in err for err in hardcoded_res.errors),
        )

        minimal_armor = "function tick(o) { return { orders: [] }; }"
        warn_res = example.validate_controller_source(
            minimal_armor,
            theater="armor",
        )
        self.assertTrue(warn_res.ok)
        self.assertEqual(len(warn_res.warnings), 1)
        self.assertIn("terrainSpeed", warn_res.warnings[0])

    async def test_agent_upload_gate_enforces_exact_source_validation(
        self,
    ) -> None:
        """End-to-end Agent loop blocks upload_version until exact pass."""
        bad_source = "function helper() { fetch('https://bad.test'); }"
        good_source_a = (
            "globalThis.controller = { "
            "tick(o) { return o.rules.terrainSpeed ? {} : {}; } };"
        )
        unvalidated_source_b = (
            "globalThis.controller = { "
            "tick(o) { return o.rules.terrainSpeed ? { v: 2 } : {}; } };"
        )

        upload_stub = _FakeUploadVersionTool()
        mcp_client = await example.create_battle_training_client(
            enable_write_tools=True,
        )
        mcp_client._cached_tools = []

        mock_model = _ScriptedChatModel(
            [
                # 1. Try uploading before validating -> must be DENIED.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_1",
                            name=upload_stub.name,
                            input=json.dumps(
                                {
                                    "bot": "demo-bot",
                                    "label": "v1",
                                    "source": good_source_a,
                                },
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 2. Validate a broken controller -> ok=false.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_2",
                            name=example.VALIDATE_TOOL_NAME,
                            input=json.dumps(
                                {"source": bad_source, "theater": "armor"},
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 3. Attempt uploading the broken controller -> must be DENIED.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_3",
                            name=upload_stub.name,
                            input=json.dumps(
                                {
                                    "bot": "demo-bot",
                                    "label": "v1-bad",
                                    "source": bad_source,
                                },
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 4. Validate good_source_a -> ok=true, digest recorded.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_4",
                            name=example.VALIDATE_TOOL_NAME,
                            input=json.dumps(
                                {"source": good_source_a, "theater": "armor"},
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 5. Try swapping to unvalidated_source_b -> must be DENIED.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_5",
                            name=upload_stub.name,
                            input=json.dumps(
                                {
                                    "bot": "demo-bot",
                                    "label": "v1-swap",
                                    "source": unvalidated_source_b,
                                },
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 6. Upload the exact validated good_source_a -> ALLOWED.
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_6",
                            name=upload_stub.name,
                            input=json.dumps(
                                {
                                    "bot": "demo-bot",
                                    "label": "v1-good",
                                    "source": good_source_a,
                                },
                            ),
                        ),
                    ],
                    is_last=True,
                ),
                # 7. Final summary response.
                ChatResponse(
                    content=[TextBlock(text="Uploaded validated v1-good.")],
                    is_last=True,
                ),
            ],
        )

        agent, upload_gate = example.build_arena_agent(
            model=mock_model,
            mcp_client=mcp_client,
            enable_write_tools=True,
        )
        agent.injection_config = InjectionConfig(inject_runtime_state=False)
        agent.toolkit.tool_groups[0].tools.append(upload_stub)

        reply = await agent.reply(
            UserMsg("user", "Validate and upload the Armor controller."),
        )

        self.assertEqual(
            reply.get_text_content(),
            "Uploaded validated v1-good.",
        )
        self.assertEqual(len(upload_stub.calls), 1)
        self.assertEqual(upload_stub.calls[0]["label"], "v1-good")
        self.assertEqual(upload_stub.calls[0]["source"], good_source_a)
        self.assertIn(
            example.compute_source_sha256(good_source_a),
            upload_gate.validated_digests,
        )
        self.assertNotIn(
            example.compute_source_sha256(bad_source),
            upload_gate.validated_digests,
        )

    async def test_upload_gate_short_circuits_payout_wallet_denial(
        self,
    ) -> None:
        """Middleware denies set_payout_wallet even without engine rules."""
        mcp_client = await example.create_battle_training_client(
            enable_write_tools=True,
        )
        agent, _ = example.build_arena_agent(
            model=_ScriptedChatModel(),
            mcp_client=mcp_client,
            enable_write_tools=True,
        )
        engine_spy = AsyncMock()
        with patch.object(agent._engine, "check_permission", new=engine_spy):
            decision = await agent._check_permission(
                ToolCallBlock(
                    id="call_payout",
                    name="mcp__battle_training__set_payout_wallet",
                    input="{}",
                ),
                AsyncMock(spec=ToolBase),
                {"address": "0x0000000000000000000000000000000000000000"},
            )

        self.assertEqual(decision.behavior, PermissionBehavior.DENY)
        engine_spy.assert_not_awaited()

    async def test_probe_arena_mcp_offline_report(self) -> None:
        """probe_arena_mcp returns complete telemetry using a fake client."""
        all_names = sorted(
            example.PUBLIC_READ_ONLY_TOOLS
            | example.AUTH_READ_ONLY_TOOLS
            | example.OPT_IN_WRITE_TOOLS
            | example.BLOCKED_TOOLS,
        )
        raw_tools = [
            mcp.types.Tool(
                name=tool_name,
                description=f"Tool {tool_name}",
                input_schema={"type": "object", "properties": {}},
            )
            for tool_name in all_names
        ]
        fake_client = _FakeProbeMCPClient(
            url=example.DEFAULT_MCP_URL,
            raw_tools=raw_tools,
            enabled_names=sorted(example.PUBLIC_READ_ONLY_TOOLS),
            live_payload={
                "live": [
                    {"id": "m_1", "ladder": "armor"},
                    {"id": "m_2", "ladder": "space"},
                ],
            },
            starter_source=(
                "globalThis.controller = { "
                "tick(o) { return o.rules.terrainSpeed ? {} : {}; } };"
            ),
            is_stateful=True,
        )

        with patch.object(
            example,
            "create_battle_training_client",
            new=AsyncMock(return_value=fake_client),
        ):
            report = await example.probe_arena_mcp(
                is_stateful=True,
                validate_starter="armor",
            )

        self.assertFalse(fake_client.is_connected)
        self.assertEqual(report["discovered_count"], 21)
        self.assertEqual(report["enabled_count"], 12)
        self.assertTrue(report["payout_wallet_blocked"])
        self.assertEqual(report["live_match_count"], 2)
        self.assertEqual(report["live_ladders_seen"], ["armor", "space"])
        self.assertTrue(report["starter_validation"]["ok"])
        self.assertEqual(report["starter_validation"]["errors"], [])
        self.assertEqual(report["starter_validation"]["warnings"], [])
