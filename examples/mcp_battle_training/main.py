# -*- coding: utf-8 -*-
"""Connect an AgentScope agent to the battle.training Streamable HTTP MCP.

This standalone example demonstrates how to integrate AgentScope's native
:class:`~agentscope.mcp.MCPClient` with a remote Streamable HTTP MCP server
(``https://api.battle.training/mcp``) using defense-in-depth controls:

- Strict HTTPS endpoint validation before constructing :class:`HttpMCPConfig`.
- Optional Bearer credentials attached via
  :meth:`MCPClient.set_runtime_headers` so secrets stay out of serialized
  ``mcp_config`` payloads.
- ``trust_annotations=False`` combined with fail-closed tool allowlisting
  (``enable_tools`` / ``disable_tools``) and explicit
  :class:`~agentscope.permission.PermissionContext` rules.
- A custom :class:`~agentscope.middleware.MiddlewareBase`
  (``ControllerUploadGateMiddleware``) that requires local JavaScript
  controller preflight validation via ``validate_battle_controller`` before
  permitting ``upload_version``.
- A keyless ``--probe`` mode that connects live over Streamable HTTP to inspect
  discovered tool tiers, arena telemetry, and optional starter controllers
  without requiring an LLM API key.
"""
import argparse
import asyncio
from dataclasses import dataclass
import hashlib
import ipaddress
import json
import os
import re
import sys
from typing import Any, AsyncGenerator, Awaitable, Callable, Iterable, Literal
from urllib.parse import urlsplit

from agentscope.agent import Agent
from agentscope.credential import OpenAICredential
from agentscope.mcp import HttpMCPConfig, MCPClient
from agentscope.message import Msg, TextBlock, ToolResultState, UserMsg
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatModelBase, OpenAIChatModel
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolResponse, Toolkit

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
DEFAULT_MCP_NAME = "battle_training"
DEFAULT_USER_AGENT = "agentscope-battle-training-example/0.1"
DEFAULT_HTTP_TIMEOUT = 20.0
VALIDATE_TOOL_NAME = "validate_battle_controller"
MAX_CONTROLLER_BYTES = 262_144  # Matches upload_version source maxLength.

VALID_THEATERS: frozenset[str] = frozenset({"armor", "sub", "air", "space"})

PUBLIC_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_started",
        "controller_api",
        "get_starter",
        "get_starter_sub",
        "get_rules",
        "get_bot",
        "get_ladder",
        "list_matches",
        "get_match",
        "list_ladders",
        "get_cup",
        "get_live",
    },
)

AUTH_READ_ONLY_TOOLS: frozenset[str] = frozenset({"whoami"})

OPT_IN_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "create_account",
        "create_bot",
        "set_bot_x",
        "set_operator_x",
        "upload_version",
        "enrol_ladder",
        "scrimmage",
    },
)

# Financial / payout configuration is never exposed to autonomous execution.
BLOCKED_TOOLS: frozenset[str] = frozenset({"set_payout_wallet"})

_FORBIDDEN_JS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fetch()", re.compile(r"\bfetch\s*\(")),
    ("require()", re.compile(r"\brequire\s*\(")),
    ("eval()", re.compile(r"\beval\s*\(")),
    ("Function constructor", re.compile(r"\b(?:new\s+)?Function\s*\(")),
    ("process global", re.compile(r"(?<![.\w$])process(?![\w$])")),
    ("dynamic import()", re.compile(r"\bimport\s*\(")),
    ("ES module import", re.compile(r"(?:^|[\n;])\s*import\s+")),
    ("XMLHttpRequest", re.compile(r"(?<![.\w$])XMLHttpRequest(?![\w$])")),
    ("WebSocket", re.compile(r"(?<![.\w$])WebSocket(?![\w$])")),
    ("setTimeout()", re.compile(r"\bsetTimeout\s*\(")),
    ("setInterval()", re.compile(r"\bsetInterval\s*\(")),
)

_TICK_ENTRY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfunction\s+tick\s*\("),
    re.compile(r"\b(?:const|let|var)\s+tick\s*="),
    re.compile(r"\b(?:module\.)?exports\.tick\s*="),
    re.compile(r"\bexport\s+(?:default\s+)?function\s+tick\s*\("),
    re.compile(r"(?:^|[\n,{;\s])tick\s*\([^)]*\)\s*\{"),
)

_HARDCODED_TERRAIN_CHECK = re.compile(
    r"\bterrain\b[^\n;]{0,60}(?:===|!==|==|!=|\.includes\s*\()",
)

TheaterName = Literal["armor", "sub", "air", "space"]


@dataclass(frozen=True)
class ToolClassification:
    """Least-privilege partitioning of discovered remote MCP tools."""

    read_only: tuple[str, ...]
    auth_read_only: tuple[str, ...]
    write: tuple[str, ...]
    blocked: tuple[str, ...]
    unrecognized: tuple[str, ...]

    def to_dict(self) -> dict[str, list[str]]:
        """Serialize the classification to JSON-friendly lists."""
        return {
            "read_only": list(self.read_only),
            "auth_read_only": list(self.auth_read_only),
            "write": list(self.write),
            "blocked": list(self.blocked),
            "unrecognized": list(self.unrecognized),
        }


@dataclass(frozen=True)
class ControllerValidationResult:
    """Structured outcome of local JavaScript controller validation."""

    ok: bool
    theater: str
    sha256: str
    byte_length: int
    errors: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the validation result to a JSON-friendly dictionary."""
        return {
            "ok": self.ok,
            "theater": self.theater,
            "sha256": self.sha256,
            "byte_length": self.byte_length,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def validate_mcp_url(
    url: str,
    *,
    allow_insecure_local: bool = False,
) -> str:
    """Validate an MCP endpoint URL before opening an HTTP transport.

    By default only public ``https://`` URLs without embedded credentials,
    loopback hosts, or private/link-local IP literals are accepted.

    Args:
        url (`str`):
            Candidate Streamable HTTP MCP URL.
        allow_insecure_local (`bool`, optional):
            Permit ``http://127.0.0.1`` or ``http://localhost`` for local
            testing. Defaults to ``False``.

    Returns:
        `str`:
            The normalized URL string.

    Raises:
        `ValueError`:
            If the URL fails scheme, credential, or host checks.
    """
    cleaned = url.strip()
    if not cleaned:
        raise ValueError("MCP URL must not be empty.")

    parsed = urlsplit(cleaned)
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError(f"MCP URL must include a hostname: {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("MCP URL must not contain embedded credentials.")

    is_local_host = hostname in {"localhost", "127.0.0.1", "::1"}
    if allow_insecure_local and parsed.scheme == "http" and is_local_host:
        return cleaned

    if parsed.scheme != "https":
        raise ValueError(
            f"MCP URL must use https:// (got scheme {parsed.scheme!r}).",
        )
    if is_local_host or hostname.endswith(".local"):
        raise ValueError(
            f"Refusing loopback/local hostname {hostname!r} without "
            "allow_insecure_local=True.",
        )

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None and any(
        (
            ip_obj.is_private,
            ip_obj.is_loopback,
            ip_obj.is_link_local,
            ip_obj.is_reserved,
            ip_obj.is_multicast,
            ip_obj.is_unspecified,
        ),
    ):
        raise ValueError(
            f"Refusing non-public IP address {hostname!r} for remote MCP URL.",
        )

    return cleaned


def classify_arena_tools(
    discovered_names: Iterable[str],
) -> ToolClassification:
    """Partition discovered MCP tool names into privilege tiers.

    Args:
        discovered_names (`Iterable[str]`):
            Raw tool names reported by the remote MCP server.

    Returns:
        `ToolClassification`:
            Sorted tuples of tools grouped by privilege tier.
    """
    unique_names = sorted(set(discovered_names))
    read_only = tuple(n for n in unique_names if n in PUBLIC_READ_ONLY_TOOLS)
    auth_read_only = tuple(
        n for n in unique_names if n in AUTH_READ_ONLY_TOOLS
    )
    write = tuple(n for n in unique_names if n in OPT_IN_WRITE_TOOLS)
    blocked = tuple(n for n in unique_names if n in BLOCKED_TOOLS)
    known = (
        PUBLIC_READ_ONLY_TOOLS
        | AUTH_READ_ONLY_TOOLS
        | OPT_IN_WRITE_TOOLS
        | BLOCKED_TOOLS
    )
    unrecognized = tuple(n for n in unique_names if n not in known)
    return ToolClassification(
        read_only=read_only,
        auth_read_only=auth_read_only,
        write=write,
        blocked=blocked,
        unrecognized=unrecognized,
    )


def select_enabled_tools(
    *,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
    discovered_names: Iterable[str] | None = None,
) -> list[str]:
    """Build a fail-closed allowlist of MCP tool names.

    Only known public read-only tools are enabled by default. ``whoami`` is
    added when an API key is configured, and mutating tools are added only when
    ``enable_write_tools=True``. ``set_payout_wallet`` and any unrecognized
    remote tools are never selected.

    Args:
        has_api_key (`bool`, optional):
            Whether ``BATTLE_TRAINING_API_KEY`` is configured.
        enable_write_tools (`bool`, optional):
            Whether non-financial mutating tools should be exposed.
        discovered_names (`Iterable[str] | None`, optional):
            If provided, intersect the allowlist with the server's advertised
            tools so unknown names are excluded.

    Returns:
        `list[str]`:
            Sorted list of allowed raw MCP tool names.
    """
    allowed = set(PUBLIC_READ_ONLY_TOOLS)
    if has_api_key:
        allowed |= AUTH_READ_ONLY_TOOLS
    if enable_write_tools:
        allowed |= OPT_IN_WRITE_TOOLS
    allowed -= BLOCKED_TOOLS

    if discovered_names is not None:
        allowed &= set(discovered_names)
    return sorted(allowed)


def compute_source_sha256(source: str) -> str:
    """Compute a deterministic SHA-256 digest for controller source text."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def strip_js_comments_and_strings(source: str) -> str:
    """Mask JS comments and string/template text while preserving expressions.

    Line breaks are preserved so line-anchored checks keep working, and
    expressions inside template literal interpolations (``${...}``) remain
    visible to static checks.

    Args:
        source (`str`):
            Raw JavaScript controller source.

    Returns:
        `str`:
            Sanitized source text with comments and literal contents replaced
            by spaces.
    """
    out: list[str] = []
    n = len(source)
    i = 0
    # Track brace nesting inside `${...}` interpolations so closing `}` resumes
    # scanning the enclosing template literal.
    template_expr_depths: list[int] = []

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (
                source[i] == "*" and source[i + 1] == "/"
            ):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue

        if ch in ("'", '"'):
            quote = ch
            i += 1
            out.append(" ")
            while i < n:
                cur = source[i]
                if cur == "\\":
                    i += 2
                    continue
                if cur == quote:
                    i += 1
                    break
                if cur == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
            continue

        if ch == "`":
            i = _consume_template_segment(
                source,
                i + 1,
                out,
                template_expr_depths,
            )
            continue

        if template_expr_depths:
            if ch == "{":
                template_expr_depths[-1] += 1
                out.append(ch)
                i += 1
                continue
            if ch == "}":
                if template_expr_depths[-1] == 0:
                    template_expr_depths.pop()
                    out.append(" ")
                    i = _consume_template_segment(
                        source,
                        i + 1,
                        out,
                        template_expr_depths,
                    )
                    continue
                template_expr_depths[-1] -= 1

        out.append(ch)
        i += 1

    return "".join(out)


def _consume_template_segment(
    source: str,
    start: int,
    out: list[str],
    template_expr_depths: list[int],
) -> int:
    """Consume template literal characters until closing backtick or `${`."""
    n = len(source)
    i = start
    out.append(" ")
    while i < n:
        cur = source[i]
        if cur == "\\":
            i += 2
            continue
        if cur == "`":
            out.append(" ")
            return i + 1
        if cur == "$" and i + 1 < n and source[i + 1] == "{":
            template_expr_depths.append(0)
            out.append(" ")
            return i + 2
        if cur == "\n":
            out.append("\n")
        i += 1
    out.append(" ")
    return n


def validate_controller_source(
    source: str,
    theater: str = "armor",
) -> ControllerValidationResult:
    """Run deterministic local preflight checks on a JavaScript controller.

    Checks performed:
    - Supported theater (``armor``, ``sub``, ``air``, or ``space``).
    - Non-empty UTF-8 source within the 262,144-byte upload limit.
    - Required ``tick(...)`` entry point.
    - Absence of forbidden host/network APIs outside comments and strings.
    - Season 3 Armor advisory check for ``terrainSpeed`` passability lookups.

    Args:
        source (`str`):
            JavaScript controller source code.
        theater (`str`, optional):
            Arena theater name (``armor``, ``sub``, ``air``, or ``space``).

    Returns:
        `ControllerValidationResult`:
            Validation status, digest, byte length, errors, and warnings.
    """
    normalized_theater = theater.strip().lower()
    encoded = source.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    errors: list[str] = []
    warnings: list[str] = []

    if normalized_theater not in VALID_THEATERS:
        allowed = ", ".join(sorted(VALID_THEATERS))
        errors.append(
            f"Unsupported theater {theater!r}; expected one of: {allowed}.",
        )

    if not source.strip():
        errors.append("Controller source must not be empty.")
        return ControllerValidationResult(
            ok=False,
            theater=normalized_theater,
            sha256=digest,
            byte_length=len(encoded),
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    if len(encoded) > MAX_CONTROLLER_BYTES:
        errors.append(
            f"Controller size {len(encoded)} bytes exceeds the "
            f"{MAX_CONTROLLER_BYTES}-byte upload_version limit.",
        )

    stripped = strip_js_comments_and_strings(source)

    if not any(pattern.search(stripped) for pattern in _TICK_ENTRY_PATTERNS):
        errors.append(
            "Missing required tick(...) controller entry point.",
        )

    for label, pattern in _FORBIDDEN_JS_PATTERNS:
        if pattern.search(stripped):
            errors.append(
                f"Forbidden isolated-VM API detected: {label}.",
            )

    if normalized_theater == "armor" and "terrainSpeed" not in stripped:
        if _HARDCODED_TERRAIN_CHECK.search(stripped):
            errors.append(
                "Season 3 Armor controller compares terrain classes directly "
                "without consulting rules.terrainSpeed (may break on city "
                "building/bridge tiles).",
            )
        else:
            warnings.append(
                "Season 3 Armor controllers should query rules.terrainSpeed "
                "for hull passability across nature, city, and gorge maps.",
            )

    return ControllerValidationResult(
        ok=not errors,
        theater=normalized_theater,
        sha256=digest,
        byte_length=len(encoded),
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def validate_battle_controller(
    source: str,
    theater: TheaterName = "armor",
) -> str:
    """Validate a battle.training JavaScript controller locally before upload.

    Args:
        source (str): JavaScript source code of the bot controller.
        theater (str): Arena theater ("armor", "sub", "air", or "space").

    Returns:
        str: JSON validation report containing ok, sha256, errors, and
        warnings.
    """
    result = validate_controller_source(source, theater=theater)
    return json.dumps(result.to_dict(), indent=2)


async def create_battle_training_client(
    *,
    url: str = DEFAULT_MCP_URL,
    name: str = DEFAULT_MCP_NAME,
    api_key: str | None = None,
    is_stateful: bool = False,
    enable_write_tools: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    allow_insecure_local: bool = False,
) -> MCPClient:
    """Create a hardened Streamable HTTP MCPClient for battle.training.

    Key security properties:
    - Validates the endpoint URL via :func:`validate_mcp_url`.
    - Sets ``trust_annotations=False`` so remote self-reported ``readOnlyHint``
      annotations cannot silently auto-allow tools.
    - Applies fail-closed ``enable_tools`` and permanent ``disable_tools``.
    - Attaches optional Bearer auth via :meth:`MCPClient.set_runtime_headers`
      so credentials never enter ``mcp_config`` or ``model_dump()``.

    Args:
        url (`str`, optional):
            Streamable HTTP MCP endpoint URL.
        name (`str`, optional):
            MCP client identifier (used in ``mcp__<name>__<tool>`` names).
        api_key (`str | None`, optional):
            Optional ``BATTLE_TRAINING_API_KEY`` Bearer token.
        is_stateful (`bool`, optional):
            Use a persistent Streamable HTTP session (requires ``connect()``
            and ``close()``). Defaults to ``False`` (stateless).
        enable_write_tools (`bool`, optional):
            Opt in to non-financial mutating arena tools. Defaults to False.
        timeout (`float`, optional):
            HTTP request timeout in seconds.
        allow_insecure_local (`bool`, optional):
            Allow local ``http://127.0.0.1`` / ``http://localhost`` URLs.

    Returns:
        `MCPClient`:
            Configured Streamable HTTP MCP client.
    """
    validated_url = validate_mcp_url(
        url,
        allow_insecure_local=allow_insecure_local,
    )
    cleaned_key = (api_key or "").strip()
    enabled = select_enabled_tools(
        has_api_key=bool(cleaned_key),
        enable_write_tools=enable_write_tools,
    )
    disabled = sorted(BLOCKED_TOOLS)

    client = MCPClient(
        name=name,
        is_stateful=is_stateful,
        trust_annotations=False,
        enable_tools=enabled,
        disable_tools=disabled,
        execution_timeout=timeout,
        mcp_config=HttpMCPConfig(
            url=validated_url,
            headers={"User-Agent": DEFAULT_USER_AGENT},
            timeout=timeout,
        ),
    )

    if cleaned_key:
        await client.set_runtime_headers(
            {"Authorization": f"Bearer {cleaned_key}"},
        )

    return client


def build_permission_context(
    *,
    mcp_name: str = DEFAULT_MCP_NAME,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
) -> PermissionContext:
    """Build an explicit fail-closed :class:`PermissionContext` for the arena.

    Because :func:`create_battle_training_client` sets
    ``trust_annotations=False``, AgentScope will not auto-allow remote MCP
    tools based on self-reported annotations. This policy uses
    ``PermissionMode.DONT_ASK`` with explicit allow rules only for approved
    tools and explicit deny rules for blocked or disabled mutating tools.

    Args:
        mcp_name (`str`, optional):
            MCP client name used to compose ``mcp__<name>__<tool>`` names.
        has_api_key (`bool`, optional):
            Whether authenticated read-only tools (``whoami``) are allowed.
        enable_write_tools (`bool`, optional):
            Whether non-financial mutating tools are permitted (subject to
            ``ControllerUploadGateMiddleware`` for ``upload_version``).

    Returns:
        `PermissionContext`:
            Configured fail-closed permission context.
    """
    allowed_raw = select_enabled_tools(
        has_api_key=has_api_key,
        enable_write_tools=enable_write_tools,
    )
    denied_raw = sorted(
        (BLOCKED_TOOLS | OPT_IN_WRITE_TOOLS | AUTH_READ_ONLY_TOOLS)
        - set(allowed_raw),
    )

    allow_rules: dict[str, list[PermissionRule]] = {
        VALIDATE_TOOL_NAME: [
            PermissionRule(
                tool_name=VALIDATE_TOOL_NAME,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="examplePolicy",
            ),
        ],
    }
    for raw_name in allowed_raw:
        model_tool_name = f"mcp__{mcp_name}__{raw_name}"
        allow_rules[model_tool_name] = [
            PermissionRule(
                tool_name=model_tool_name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="examplePolicy",
            ),
        ]

    deny_rules: dict[str, list[PermissionRule]] = {}
    for raw_name in denied_raw:
        model_tool_name = f"mcp__{mcp_name}__{raw_name}"
        deny_rules[model_tool_name] = [
            PermissionRule(
                tool_name=model_tool_name,
                rule_content=None,
                behavior=PermissionBehavior.DENY,
                source="examplePolicy",
            ),
        ]

    return PermissionContext(
        mode=PermissionMode.DONT_ASK,
        allow_rules=allow_rules,
        deny_rules=deny_rules,
    )


class ControllerUploadGateMiddleware(MiddlewareBase):
    """Gate remote controller uploads behind passing local validation.

    This middleware demonstrates two AgentScope lifecycle hooks together:
    - :meth:`on_acting` inspects successful ``validate_battle_controller`` tool
      responses and records the SHA-256 digest of each passing controller.
    - :meth:`on_check_permission` permanently blocks ``set_payout_wallet`` and
      denies ``upload_version`` unless the exact ``source`` digest has already
      passed local validation in the current session.
    """

    def __init__(self, mcp_name: str = DEFAULT_MCP_NAME) -> None:
        """Initialize the middleware for a specific MCP client name.

        Args:
            mcp_name (`str`, optional):
                Name of the ``battle.training`` :class:`MCPClient`.
        """
        self.mcp_name = mcp_name
        self.upload_tool_name = f"mcp__{mcp_name}__upload_version"
        self.payout_tool_name = f"mcp__{mcp_name}__set_payout_wallet"
        self.validated_digests: set[str] = set()

    async def on_acting(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        """Record passing controller digests from local preflight calls."""
        del agent
        tool_call = input_kwargs["tool_call"]
        async for item in next_handler(**input_kwargs):
            if (
                tool_call.name == VALIDATE_TOOL_NAME
                and isinstance(item, ToolResponse)
                and item.state == ToolResultState.SUCCESS
            ):
                self._record_validation_response(item)
            yield item

    async def on_check_permission(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[PermissionDecision]],
    ) -> PermissionDecision:
        """Enforce payout denial and exact-source upload validation gating."""
        del agent
        tool_call = input_kwargs["tool_call"]
        tool_input = input_kwargs.get("tool_input") or {}

        if tool_call.name == self.payout_tool_name:
            return PermissionDecision(
                behavior=PermissionBehavior.DENY,
                message=(
                    "set_payout_wallet is permanently blocked from autonomous "
                    "agent execution."
                ),
            )

        if tool_call.name == self.upload_tool_name:
            source = tool_input.get("source")
            if not isinstance(source, str) or not source.strip():
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message=(
                        "upload_version denied: controller source must be a "
                        "non-empty JavaScript string."
                    ),
                )
            digest = compute_source_sha256(source)
            if digest not in self.validated_digests:
                return PermissionDecision(
                    behavior=PermissionBehavior.DENY,
                    message=(
                        "upload_version denied: run "
                        "validate_battle_controller on this exact source and "
                        "confirm ok=true before uploading."
                    ),
                )

        return await next_handler(**input_kwargs)

    def _record_validation_response(self, response: ToolResponse) -> None:
        """Parse JSON text blocks from ``validate_battle_controller``."""
        text_parts = [
            block.text
            for block in response.content
            if isinstance(block, TextBlock)
        ]
        if not text_parts:
            return
        try:
            payload = json.loads("\n".join(text_parts))
        except json.JSONDecodeError:
            return
        if (
            isinstance(payload, dict)
            and payload.get("ok") is True
            and isinstance(payload.get("sha256"), str)
        ):
            self.validated_digests.add(payload["sha256"])


def build_arena_agent(
    *,
    model: ChatModelBase,
    mcp_client: MCPClient,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
) -> tuple[Agent, ControllerUploadGateMiddleware]:
    """Assemble an AgentScope :class:`Agent` wired to battle.training MCP.

    Args:
        model (`ChatModelBase`):
            Chat model driving the agent.
        mcp_client (`MCPClient`):
            Configured Streamable HTTP MCP client (already connected if
            ``is_stateful=True``).
        has_api_key (`bool`, optional):
            Whether authenticated read-only tools are enabled.
        enable_write_tools (`bool`, optional):
            Whether opt-in write tools are permitted.

    Returns:
        `tuple[Agent, ControllerUploadGateMiddleware]`:
            The configured agent and its upload-gate middleware instance.
    """
    validator_tool = FunctionTool(
        validate_battle_controller,
        name=VALIDATE_TOOL_NAME,
        is_read_only=True,
    )
    toolkit = Toolkit(
        tools=[validator_tool],
        mcps=[mcp_client],
    )
    permission_context = build_permission_context(
        mcp_name=mcp_client.name,
        has_api_key=has_api_key,
        enable_write_tools=enable_write_tools,
    )
    upload_gate = ControllerUploadGateMiddleware(mcp_name=mcp_client.name)
    system_prompt = (
        "You are an AgentScope tactical scouting and controller-engineering "
        "assistant connected to the battle.training remote MCP server. "
        "Inspect rules, ladders, live matches, and starter controllers using "
        "the MCP tools. Before proposing or uploading any JavaScript "
        "controller version, always run validate_battle_controller and fix "
        "all reported errors."
    )
    agent = Agent(
        name="battle_training_scout",
        system_prompt=system_prompt,
        model=model,
        toolkit=toolkit,
        middlewares=[upload_gate],
        state=AgentState(permission_context=permission_context),
    )
    return agent, upload_gate


def _extract_tool_text(response: Any) -> str:
    """Extract concatenated text content from an AgentScope ToolResponse."""
    blocks = getattr(response, "content", None) or []
    return "\n".join(
        block.text for block in blocks if isinstance(block, TextBlock)
    )


async def probe_arena_mcp(
    *,
    url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    is_stateful: bool = False,
    enable_write_tools: bool = False,
    validate_starter: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    allow_insecure_local: bool = False,
) -> dict[str, Any]:
    """Probe the remote battle.training Streamable HTTP MCP without an LLM.

    Args:
        url (`str`, optional):
            Remote Streamable HTTP MCP endpoint URL.
        api_key (`str | None`, optional):
            Optional ``BATTLE_TRAINING_API_KEY`` Bearer token.
        is_stateful (`bool`, optional):
            Use a stateful Streamable HTTP session when ``True``.
        enable_write_tools (`bool`, optional):
            Preview tool exposure with opt-in write tools enabled.
        validate_starter (`str | None`, optional):
            Optional theater (``armor``, ``sub``, ``air``, or ``space``) whose
            live starter controller should be fetched and validated locally.
        timeout (`float`, optional):
            HTTP timeout in seconds.
        allow_insecure_local (`bool`, optional):
            Permit ``http://127.0.0.1`` / ``http://localhost`` endpoints.

    Returns:
        `dict[str, Any]`:
            Structured probe telemetry report.
    """
    cleaned_key = (api_key or "").strip()
    client = await create_battle_training_client(
        url=url,
        api_key=cleaned_key or None,
        is_stateful=is_stateful,
        enable_write_tools=enable_write_tools,
        timeout=timeout,
        allow_insecure_local=allow_insecure_local,
    )

    if is_stateful:
        await client.connect()
    try:
        all_raw = await client.list_all_raw_tools()
        enabled_raw = await client.list_raw_tools()
        all_names = [tool.name for tool in all_raw]
        enabled_names = [tool.name for tool in enabled_raw]
        classification = classify_arena_tools(all_names)

        report: dict[str, Any] = {
            "url": client.mcp_config.url,
            "is_stateful": is_stateful,
            "trust_annotations": client.trust_annotations,
            "has_api_key": bool(cleaned_key),
            "enable_write_tools": enable_write_tools,
            "discovered_count": len(all_names),
            "enabled_count": len(enabled_names),
            "enabled_tools": sorted(enabled_names),
            "payout_wallet_blocked": "set_payout_wallet" not in enabled_names,
            "classification": classification.to_dict(),
        }

        if "get_live" in enabled_names:
            live_tool = await client.get_tool("get_live")
            live_resp = await live_tool()
            live_text = _extract_tool_text(live_resp)
            try:
                live_payload = json.loads(live_text)
            except json.JSONDecodeError:
                live_payload = {"raw_preview": live_text[:200]}
            if isinstance(live_payload, dict) and isinstance(
                live_payload.get("live"),
                list,
            ):
                report["live_match_count"] = len(live_payload["live"])
                report["live_ladders_seen"] = sorted(
                    {
                        str(item.get("ladder"))
                        for item in live_payload["live"]
                        if isinstance(item, dict) and item.get("ladder")
                    },
                )
            else:
                report["live_preview"] = live_payload

        if validate_starter:
            starter_theater = validate_starter.strip().lower()
            if starter_theater not in VALID_THEATERS:
                allowed = ", ".join(sorted(VALID_THEATERS))
                raise ValueError(
                    f"Unsupported --validate-starter {validate_starter!r}; "
                    f"expected one of: {allowed}.",
                )
            starter_tool = await client.get_tool("get_starter")
            starter_resp = await starter_tool(theater=starter_theater)
            starter_source = _extract_tool_text(starter_resp)
            validation = validate_controller_source(
                starter_source,
                theater=starter_theater,
            )
            report["starter_validation"] = validation.to_dict()

        return report
    finally:
        if is_stateful and client.is_connected:
            await client.close()


async def run_agent_prompt(
    *,
    prompt: str,
    model: ChatModelBase,
    url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    is_stateful: bool = False,
    enable_write_tools: bool = False,
    timeout: float = DEFAULT_HTTP_TIMEOUT,
    allow_insecure_local: bool = False,
) -> Msg:
    """Run one AgentScope agent turn against the battle.training MCP server."""
    cleaned_key = (api_key or "").strip()
    client = await create_battle_training_client(
        url=url,
        api_key=cleaned_key or None,
        is_stateful=is_stateful,
        enable_write_tools=enable_write_tools,
        timeout=timeout,
        allow_insecure_local=allow_insecure_local,
    )
    if is_stateful:
        await client.connect()
    try:
        agent, _ = build_arena_agent(
            model=model,
            mcp_client=client,
            has_api_key=bool(cleaned_key),
            enable_write_tools=enable_write_tools,
        )
        return await agent.reply(UserMsg("user", prompt))
    finally:
        if is_stateful and client.is_connected:
            await client.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for the battle.training MCP example."""
    parser = argparse.ArgumentParser(
        description=(
            "Connect an AgentScope agent to the battle.training Streamable "
            "HTTP MCP server with fail-closed tool permissions."
        ),
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_MCP_URL,
        help=f"Streamable HTTP MCP URL (default: {DEFAULT_MCP_URL}).",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run a keyless live MCP discovery and telemetry probe.",
    )
    parser.add_argument(
        "--validate-starter",
        choices=sorted(VALID_THEATERS),
        default=None,
        help="With --probe, fetch and validate a live theater starter.",
    )
    parser.add_argument(
        "--stateful",
        action="store_true",
        help="Use a stateful Streamable HTTP MCP session.",
    )
    parser.add_argument(
        "--enable-write-tools",
        action="store_true",
        help=(
            "Opt in to non-financial mutating MCP tools "
            "(set_payout_wallet remains permanently blocked)."
        ),
    )
    parser.add_argument(
        "--model",
        default="gpt-4.1-mini",
        help="OpenAI-compatible chat model name (default: gpt-4.1-mini).",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "Inspect the available battle.training ladders and current live "
            "matches, then summarize the active theaters."
        ),
        help="User prompt when running the full AgentScope agent.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_HTTP_TIMEOUT,
        help=f"HTTP timeout in seconds (default: {DEFAULT_HTTP_TIMEOUT}).",
    )
    return parser


def main() -> None:
    """CLI entry point for probing or running the battle.training agent."""
    parser = build_arg_parser()
    args = parser.parse_args()
    arena_api_key = os.environ.get("BATTLE_TRAINING_API_KEY")

    if args.probe:
        report = asyncio.run(
            probe_arena_mcp(
                url=args.url,
                api_key=arena_api_key,
                is_stateful=args.stateful,
                enable_write_tools=args.enable_write_tools,
                validate_starter=args.validate_starter,
                timeout=args.timeout,
            ),
        )
        print(json.dumps(report, indent=2))
        return

    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        parser.error(
            "Set OPENAI_API_KEY to run the agent, or pass --probe for "
            "keyless MCP inspection.",
        )

    model = OpenAIChatModel(
        credential=OpenAICredential(
            api_key=openai_api_key,
            base_url=os.environ.get("OPENAI_BASE_URL"),
        ),
        model=args.model,
        stream=False,
    )
    response = asyncio.run(
        run_agent_prompt(
            prompt=args.prompt,
            model=model,
            url=args.url,
            api_key=arena_api_key,
            is_stateful=args.stateful,
            enable_write_tools=args.enable_write_tools,
            timeout=args.timeout,
        ),
    )
    print(response.get_text_content())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
