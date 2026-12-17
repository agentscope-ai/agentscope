# -*- coding: utf-8 -*-
"""Host-side client for the in-sandbox MCP gateway, driven through
``backend.exec_shell``.

Three classes:

* :class:`GatewayClient` — workspace-side facade over ``/health`` and
  ``/mcps``. Used by the sandboxed workspaces for top-level operations.
* :class:`GatewayMCPClient` — an :class:`MCPClient` subclass whose
  protocol behaviour is replaced by gateway-relayed calls. Local
  stdio/HTTP machinery is bypassed; ``model_post_init`` is a no-op;
  ``connect`` / ``close`` / ``list_raw_tools`` / ``get_tool`` all
  round-trip through ``/mcps``.
* :class:`GatewayMCPTool` — :class:`ToolBase` whose ``__call__``
  invokes the upstream tool through the gateway's tool routes.

Every request runs inside the sandbox: the host writes an optional
body to a sandbox tempfile, spawns a small Python shim via
:meth:`BackendBase.exec_shell` (see :mod:`._gateway_shim`), and parses
the JSON envelope the shim prints on stdout. No host→sandbox network
reachability is required — the gateway only binds sandbox loopback.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import os
import re
import secrets
import uuid
from contextlib import nullcontext
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import quote, urlencode

import mcp.types
from pydantic import PrivateAttr

from .._logging import logger
from ..mcp import MCPClient
from ..message import ToolResultState
from ..permission import (
    PermissionBehavior,
    PermissionDecision,
)
from ..tool import ToolBase, ToolChunk
from ._gateway_shim import (
    BODY_INLINE_LIMIT,
    SANDBOX_TMP_DIR,
    SHIM_SCRIPT,
)

if TYPE_CHECKING:
    from ..tool import BackendBase, ExecResult


# ── tool ───────────────────────────────────────────────────────────


_REGISTRATION_OWNER = uuid.uuid4().hex
_REGISTRATION_SEQUENCE = itertools.count(1)


def _gateway_tool_name(server: str, name: str) -> str:
    """Build a provider-safe name independently of the tool catalog."""
    literal = f"mcp__{server}__{name}"
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", literal):
        return literal

    # A single separator keeps generated aliases distinct from literals.
    # Hash both original components, including their boundary.
    identity = f"{len(server)}:{server}{name}".encode()
    digest = hashlib.sha256(identity).hexdigest()[:32]
    label = re.sub(r"[^a-zA-Z0-9-]", "-", f"{server}-{name}")
    budget = 64 - len("mcp__-") - len(digest)
    return f"mcp__{label[:budget]}-{digest}"


class GatewayCatalogUnavailableError(RuntimeError):
    """The gateway may still be able to list enabled tools."""


class GatewayMCPTool(ToolBase):
    """An MCP tool whose ``__call__`` is one ``exec_shell``-driven
    request to the gateway.

    Mirrors :class:`agentscope.tool.MCPTool` field-by-field so the
    toolkit treats it identically (same ``name`` format, same
    permission policy) — only the call path changes.
    """

    is_mcp: bool = True
    is_state_injected: bool = False
    _expected_identity: str | None = None
    _expected_definition: str | None = None

    def __init__(
        self,
        mcp_name: str,
        tool: mcp.types.Tool,
        gateway: "GatewayClient",
        agent_id: str = "",
        session_id: str = "",
        trust_annotations: bool = True,
        check_enabled: Callable[[], None] | None = None,
        registration_id: str | None = None,
    ) -> None:
        """Build a gateway-backed MCP tool.

        Mirrors the field surface of :class:`agentscope.tool.MCPTool`
        so the toolkit cannot tell the difference.

        Args:
            mcp_name (`str`):
                Upstream MCP server name; drives the visible
                ``mcp__{mcp}__{tool}`` name and the URL path.
            tool (`mcp.types.Tool`):
                Raw upstream tool descriptor as returned by the gateway.
                ``input_schema`` is forwarded verbatim;
                ``annotations.read_only_hint`` drives the permission
                policy when ``trust_annotations`` is `True`.
            gateway (`GatewayClient`):
                Facade dispatching every call through
                :meth:`GatewayClient.exec_request`.
            agent_id (`str`, defaults to ``""``):
                The agent whose gateway-side session to run against.
            session_id (`str`, defaults to ``""``):
                The session whose gateway-side session to run against.
            trust_annotations (`bool`, defaults to `True`):
                Whether to trust the tool annotations reported by the
                upstream MCP server. If `False`, the ``readOnlyHint``
                annotation is ignored and the tool is never treated as
                read-only.
            check_enabled:
                Check the owning server before sending a new call.
            registration_id:
                Identity of the gateway registration that supplied this tool.
        """
        self.mcp_name = mcp_name
        self._check_enabled = check_enabled
        self._registration_id = registration_id
        self._agent_id = agent_id
        self._session_id = session_id
        self.name = _gateway_tool_name(mcp_name, tool.name)
        original = f"mcp__{mcp_name}__{tool.name}"
        if self.name != original:
            self._legacy_restriction_name = original
        self.description = tool.description or ""

        schema = deepcopy(tool.input_schema) if tool.input_schema else {}
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        schema.setdefault("required", [])
        self.input_schema = schema

        self.is_concurrency_safe = False
        self.is_external_tool = False

        # Only honor the self-reported read-only hint for trusted servers,
        # mirroring :class:`agentscope.tool.MCPTool`.
        self.is_read_only = False
        if tool.annotations and tool.annotations.read_only_hint:
            if trust_annotations:
                self.is_read_only = True
            else:
                logger.debug(
                    "Ignored the read-only hint of MCP tool '%s' as the "
                    "annotations of MCP '%s' are not trusted.",
                    tool.name,
                    mcp_name,
                )

        self._tool = tool
        self._gateway = gateway

    async def check_permissions(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> PermissionDecision:
        """Read-only tools auto-allow; everything else defers via
        ``ASK``. Mirrors :meth:`MCPTool.check_permissions`.
        """
        if self.is_read_only:
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="This is a read-only MCP tool. Allowing execution.",
            )
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="MCP tools must be explicitly allowed by the user.",
        )

    async def __call__(self, /, **kwargs: Any) -> ToolChunk:
        """Relay a tool call without interpreting its name as URL syntax.

        4xx / 5xx responses come back as ``ToolChunk(state=ERROR)`` so
        the agent loop can reason about failure. A paused server,
        an expired registration, or a missing chunk in a successful
        response raises :class:`RuntimeError`.
        """
        name = self._tool.name
        path = f"/mcps/{self.mcp_name}/tools"
        payload: dict[str, Any] = {"arguments": kwargs}
        # RFC 3986 path-segment characters, excluding percent escapes.
        encoded = quote(name, safe="!$&'()*+,;=:@")
        if encoded == name and name not in ("", ".", ".."):
            path += "/" + name
        else:
            payload["tool"] = name
        params = {"agent_id": self._agent_id, "session_id": self._session_id}
        if self._registration_id is not None:
            params["registration_id"] = self._registration_id
        # Legacy calls share the current headers. execution_timeout bounds
        # admission during a PUT. The relay keeps its own request timeout.
        if self._expected_identity is not None:
            payload["expected_identity"] = self._expected_identity
        if self._expected_definition is not None:
            payload["expected_definition"] = self._expected_definition
        owner = self._mcp_client
        # pylint: disable-next=protected-access
        guard = (
            owner._session_call(owner.execution_timeout)
            if owner is not None and self._expected_identity is None
            else nullcontext()
        )
        async with guard:
            if self._check_enabled is not None:
                self._check_enabled()
            status, body = await self._gateway.exec_request(
                "POST",
                path,
                params=params,
                body=payload,
            )
        if status >= 400:
            detail = _safe_detail(status, body)
            if status == 405 and "tool" in payload:
                detail += (
                    ". JSON tool dispatch requires a newer gateway. "
                    "Replace the persisted _mcp_gateway_app.py with the "
                    "host's copy and restart the gateway. For a bundled "
                    "gateway, update the image and recreate the sandbox."
                )
            return ToolChunk(
                content=[{"type": "text", "text": detail}],
                state=ToolResultState.ERROR,
            )
        payload = json.loads(body)
        chunk_dict = payload.get("chunk")
        if chunk_dict is None:
            raise RuntimeError(
                f"gateway returned no chunk for {self.name!r}",
            )
        return ToolChunk.model_validate(chunk_dict)


# ── pseudo MCP client ──────────────────────────────────────────────


class GatewayMCPClient(MCPClient):
    """An :class:`MCPClient` whose protocol logic is replaced by
    gateway-relayed calls.

    Constructed from the dict returned by ``GET /mcps`` (or freshly
    from user input via :meth:`GatewayClient.make_client`). The local
    MCP machinery is short-circuited entirely:

    * ``model_post_init`` skips local configuration validation; no local
      transport is constructed by the proxy.
    * ``connect`` registers the MCP on the gateway via ``POST /mcps``.
    * ``close`` deregisters via ``DELETE /mcps/{name}``.
    * ``set_runtime_headers`` updates the registered live client.
    * ``list_raw_tools`` / ``get_tool`` fetch and wrap upstream tools.
    """

    _gateway: "GatewayClient | None" = PrivateAttr(default=None)
    _agent_id: str = PrivateAttr(default="")
    _session_id: str = PrivateAttr(default="")
    _registration_id: str | None = PrivateAttr(default=None)
    _pending_registration: tuple[str, dict[str, Any]] | None = PrivateAttr(
        default=None,
    )
    _registration_generation: int = PrivateAttr(default=0)
    _catalog_publications: int = PrivateAttr(default=0)
    _remote_identity: str | None = PrivateAttr(default=None)
    _remote_definitions: dict[str, str] = PrivateAttr(default_factory=dict)
    _registered_filters: tuple[
        list[str] | None,
        list[str] | None,
    ] | None = PrivateAttr(default=None)
    _cached_tools_filtered: bool = PrivateAttr(default=False)

    def model_post_init(self, __context: Any) -> None:
        """Leave configuration validation to the gateway-side MCP client."""
        return

    # ── lifecycle ─────────────────────────────────────────────────

    def attach(
        self,
        gateway: "GatewayClient",
        *,
        agent_id: str = "",
        session_id: str = "",
        connected: bool = False,
        registration_id: str | None = None,
    ) -> None:
        """Wire this client to a gateway facade.

        Instances come out of ``model_validate(spec)`` with the public
        field surface set but no transport wiring. ``attach`` injects
        it so :meth:`connect` / :meth:`close` / :meth:`list_raw_tools`
        can talk to the gateway.

        Args:
            gateway (`GatewayClient`):
                Facade dispatching calls through
                :meth:`GatewayClient.exec_request`.
            agent_id (`str`, defaults to ``""``):
                The agent this MCP client belongs to.
            session_id (`str`, defaults to ``""``):
                The session this MCP client belongs to. Together with
                ``agent_id`` it is sent on every ``connect`` /
                ``close`` / tool-call request so the gateway keeps one
                upstream session per agent and session.
            connected (`bool`, defaults to `False`):
                When ``True``, mark this client as already connected
                (used by :meth:`GatewayClient.list_mcps` for entries
                the gateway is already serving).
            registration_id:
                Registration identity returned by the gateway listing.
        """
        self._gateway = gateway
        self._agent_id = agent_id
        self._session_id = session_id
        self._registration_id = registration_id
        self._pending_registration = None
        self._registration_generation += 1
        self._cached_tools = None
        self._is_connected = connected
        if connected:
            spec = self.model_dump(include={"enable_tools", "disable_tools"})
            self._registered_filters = (
                spec["enable_tools"],
                spec["disable_tools"],
            )

    @property
    def _is_builtin_client(self) -> bool:
        """The gateway wraps the registered catalog without yielding."""
        return type(self) is GatewayMCPClient

    @property
    def _confirmation_identity(self) -> str:
        """A listed proxy may not know the sandbox's runtime overrides."""
        return self._remote_identity or super()._confirmation_identity

    @property
    def tool_catalog_version(self) -> tuple[tuple, int] | None:
        """Invalidate snapshots when the gateway registration changes."""
        if not self._is_builtin_client:
            return None
        scope = (*self._discovery_scope, self._registration_generation)
        return scope, self._catalog_revision

    @property
    def registration_pending(self) -> bool:
        """Whether a POST or DELETE needs reconciliation with the gateway."""
        return self._pending_registration is not None or (
            self._registration_id is not None and not self._is_connected
        )

    async def connect(self) -> None:
        """Register this MCP on the gateway via ``POST /mcps``.

        All MCPs (stateless and stateful) must be registered so that
        ``/mcps/{name}/tools/{tool}`` can locate the client.

        Raises:
            `RuntimeError`:
                Already connected, gateway unreachable, or gateway
                returned 4xx/5xx.
        """
        self._require_enabled()
        if self._is_connected:
            raise RuntimeError(
                f"MCP {self.name!r} is already connected. "
                "Call close() before reconnecting.",
            )
        assert self._gateway is not None
        if self._registration_id is not None:
            # Finish an interrupted DELETE before using a fresh identity.
            await self.close(ignore_errors=False)
            self._require_enabled()
        # Retry the same payload if the original POST lost its response.
        for attempt in range(2):
            if self._pending_registration is None:
                registration_id = (
                    f"{_REGISTRATION_OWNER}-{os.getpid()}:"
                    f"{next(_REGISTRATION_SEQUENCE)}"
                )
                body = self.model_dump(mode="json")
                if self._runtime_headers:
                    body["runtime_headers"] = dict(self._runtime_headers)
                self._pending_registration = registration_id, body
            registration_id, body = self._pending_registration
            status, resp_body = await self._gateway.exec_request(
                "POST",
                "/mcps",
                params={
                    "agent_id": self._agent_id,
                    "session_id": self._session_id,
                    "registration_id": registration_id,
                },
                body=body,
            )
            self._pending_registration = None
            if status < 400:
                break
            # A later deletion may have retired an unprocessed attempt.
            if status != 410 or attempt == 1:
                raise RuntimeError(
                    f"gateway failed to add MCP {self.name!r}: "
                    f"{_safe_detail(status, resp_body)}",
                )
        self._registered_filters = (
            body["enable_tools"],
            body["disable_tools"],
        )
        self._registration_generation += 1
        self._registration_id = registration_id
        self._cached_tools = None
        self._is_connected = True

    async def close(self, ignore_errors: bool = True) -> None:
        """Deregister this MCP via ``DELETE /mcps/{name}``.

        Delete owned registrations by ID so a delayed retry cannot remove a
        replacement. A scoped missing-registration response counts as success.

        Args:
            ignore_errors (`bool`, defaults to `True`):
                Suppress "not connected" precondition, gateway errors,
                and request exceptions. Strict mode retains ownership on
                failure so an uncertain deletion can be retried.

        Raises:
            `RuntimeError`:
                If `ignore_errors` is `False` and the client is not
                connected or the gateway rejects the removal.
            `Exception`:
                If `ignore_errors` is `False`, underlying gateway request
                exceptions propagate unchanged.
        """
        if not self._is_connected and not self.registration_pending:
            if ignore_errors:
                return
            raise RuntimeError(
                f"MCP {self.name!r} is not connected. Call connect() first.",
            )
        assert self._gateway is not None
        path = f"/mcps/{self.name}"
        registration_id = self._registration_id
        if self._pending_registration is not None:
            registration_id = self._pending_registration[0]
        if registration_id is not None:
            path += f"/registrations/{registration_id}"
        try:
            status, resp_body = await self._gateway.exec_request(
                "DELETE",
                path,
                params={
                    "agent_id": self._agent_id,
                    "session_id": self._session_id,
                },
            )
        except (asyncio.CancelledError, Exception) as exc:
            if registration_id is not None:
                # The gateway may have deleted this ID. Reserve the slot,
                # but never reuse its tools or replay its original POST.
                self._registration_id = registration_id
                self._is_connected = False
                self._pending_registration = None
            if not ignore_errors or isinstance(exc, asyncio.CancelledError):
                raise
        else:
            missing = False
            if status == 404:
                try:
                    data = json.loads(resp_body)
                    # Match _build_app._lookup in _mcp_gateway_app.py;
                    # unrelated route/proxy 404s must remain failures.
                    expected = (
                        f"{self.name!r} not found for "
                        f"agent={self._agent_id!r} "
                        f"session={self._session_id!r}"
                    )
                    missing = (
                        isinstance(data, dict)
                        and data.get("detail") == expected
                    )
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
            if status >= 400 and not missing and not ignore_errors:
                raise RuntimeError(
                    f"gateway failed to remove MCP {self.name!r}: "
                    f"{_safe_detail(status, resp_body)}",
                )
        self._is_connected = False
        self._registration_id = None
        self._pending_registration = None

    async def set_runtime_headers(
        self,
        headers: dict[str, str],
    ) -> None:
        """Replace headers on the registered gateway-side MCP client.

        Unlike a local client, the proxy must already be connected so that
        the live client exists in the workspace. :meth:`connect` sends them
        with the registration, so they survive a reconnect.

        Every successful update invalidates the proxy's tool catalog,
        including equivalent updates. A newly listed proxy cannot know
        which runtime overrides are already active on the gateway.
        Previously returned tools keep their existing schemas.

        Args:
            headers (`dict[str, str]`):
                The complete runtime header map. An empty dict clears it.

        Raises:
            `ValueError`:
                The gateway rejects an invalid or unsupported header update.
            `RuntimeError`:
                The proxy is not connected or the gateway request fails.
        """
        if not self._is_connected:
            raise RuntimeError(
                f"MCP {self.name!r} is not connected. Call connect() first.",
            )
        assert self._gateway is not None
        # Preserve the acknowledged map if the caller mutates its dict
        # while the request is in flight. Leave validation to the gateway.
        request_headers = (
            dict(headers) if isinstance(headers, dict) else headers
        )
        registration = self._registration_generation
        async with self._header_update():
            self._require_registration(registration)
            await self._put_runtime_headers(request_headers)
            self._require_registration(registration)
            self._runtime_headers = request_headers
            self._runtime_headers_generation += 1
            self._cached_tools = None

    async def _put_runtime_headers(
        self,
        request_headers: dict[str, str],
    ) -> None:
        """Keep legacy tool calls out of the PUT acknowledgement window."""
        assert self._gateway is not None
        params = {"agent_id": self._agent_id, "session_id": self._session_id}
        if self._registration_id is not None:
            params["registration_id"] = self._registration_id
        status, body = await self._gateway.exec_request(
            "PUT",
            f"/mcps/{self.name}/runtime-headers",
            params=params,
            body={"headers": request_headers},
        )
        if status == 404:
            raise RuntimeError(
                f"gateway has no runtime-headers route, or no live client "
                f"for MCP {self.name!r}: the workspace image may predate "
                f"the endpoint, or the gateway has restarted",
            )
        if status == 400:
            raise ValueError(
                f"gateway rejected runtime headers for "
                f"MCP {self.name!r}: {_safe_detail(status, body)}",
            )
        if status >= 400:
            raise RuntimeError(
                f"gateway failed to update runtime headers for "
                f"MCP {self.name!r}: {_safe_detail(status, body)}",
            )

    # ── tool discovery ────────────────────────────────────────────

    def get_model_tool_name(self, name: str) -> str:
        """Return the gateway alias advertised to the model."""
        return _gateway_tool_name(self.name, name)

    async def list_raw_tools(self) -> list[mcp.types.Tool]:
        """List enabled tools using the route available on older gateways."""
        if not self.enabled:
            return []
        filtered = self._gateway_covers_enabled_tools()
        tools = await self._fetch_gateway_tools(
            require_catalog=False,
            include_disabled=not filtered,
        )
        # A tool can be enabled while the filtered response is in flight.
        if filtered and not self._gateway_covers_enabled_tools():
            tools = await self._fetch_gateway_tools(
                require_catalog=False,
                include_disabled=True,
            )
        return [tool for tool in tools if self.is_tool_enabled(tool.name)]

    def _gateway_covers_enabled_tools(self) -> bool:
        """Whether every tool enabled here passes the registered filters."""
        if self._registered_filters is None:
            return False
        allowed, denied = self._registered_filters
        if self.enable_tools is None:
            # An open-ended list may include tools added after registration.
            return allowed is None and set(denied or ()).issubset(
                self.disable_tools or (),
            )
        enabled = set(self.enable_tools).difference(self.disable_tools or ())
        return enabled.isdisjoint(denied or ()) and (
            allowed is None or enabled.issubset(allowed)
        )

    async def list_all_raw_tools(self) -> list[mcp.types.Tool]:
        """Fetch the unfiltered upstream tool list through the gateway.

        Returns:
            `list[mcp.types.Tool]`:
                A shallow copy of every upstream tool descriptor.

        Raises:
            RuntimeError:
                Gateway returned non-2xx.
        """
        if not self.enabled:
            return []
        return await self._fetch_gateway_tools(require_catalog=True)

    async def _fetch_gateway_tools(
        self,
        *,
        require_catalog: bool,
        include_disabled: bool = False,
    ) -> list[mcp.types.Tool]:
        """Fetch descriptors from a route with the requested guarantees."""
        assert self._gateway is not None
        registration = self._registration_generation
        self._require_registration(registration)
        params = {"agent_id": self._agent_id, "session_id": self._session_id}
        if self._registration_id is not None:
            params["registration_id"] = self._registration_id
            params["include_identity"] = "true"
        route = "tool-catalog" if require_catalog else "tools"
        if include_disabled:
            params["include_disabled"] = "true"
        catalog_generation = self._tool_list_generation
        for _ in range(2):
            generation = self._runtime_headers_generation
            publications = self._catalog_publications
            status, body = await self._gateway.exec_request(
                "GET",
                f"/mcps/{self.name}/{route}",
                params=params,
            )
            self._require_registration(registration)
            if catalog_generation != self._tool_list_generation:
                raise RuntimeError(
                    f"MCP {self.name!r} catalog invalidated during discovery.",
                )
            if status >= 400:
                # A sandbox duplicate can surface as 500. Protect a newer
                # publication even when its digest and headers are unchanged.
                if (
                    status == 500
                    and generation == self._runtime_headers_generation
                    and publications == self._catalog_publications
                ):
                    self._invalidate_tool_list()
                detail = _safe_detail(status, body)
                if require_catalog and detail == "HTTP 404: Not Found":
                    raise GatewayCatalogUnavailableError(
                        "This MCP gateway cannot list disabled tools. "
                        "Update the sandbox gateway and restart it.",
                    )
                if require_catalog and status == 501:
                    raise GatewayCatalogUnavailableError(detail)
                raise RuntimeError(
                    f"gateway failed to list tools for MCP {self.name!r}: "
                    f"{detail}",
                )
            # The gateway may have produced this response before a PUT
            # completed, even though its delivery finished afterwards.
            if generation != self._runtime_headers_generation:
                continue
            data = json.loads(body)
            identity = None
            definitions = {}
            if isinstance(data, dict):
                identity = data["request_identity"]
                if "tool_identities" in data:
                    definitions = data["tool_identities"]
                    if not isinstance(definitions, dict) or any(
                        not isinstance(definitions.get(t["name"]), str)
                        or not definitions[t["name"]]
                        for t in data["tools"]
                    ):
                        raise RuntimeError(
                            "Incomplete gateway tool identities.",
                        )
                data = data["tools"]
            raw_tools = [mcp.types.Tool.model_validate(d) for d in data]
            revision = self._catalog_revision
            self._publish_tools(raw_tools)
            if (
                identity != self._remote_identity
                or definitions != self._remote_definitions
            ) and revision == self._catalog_revision:
                self._catalog_revision += 1
            self._remote_identity = identity
            self._remote_definitions = definitions
            self._catalog_publications += 1
            self._cached_tools_filtered = (
                not require_catalog
                and not include_disabled
                and self._registered_filters is not None
                and self._registered_filters != (None, None)
            )
            return list(raw_tools)
        raise RuntimeError(
            f"MCP {self.name!r} runtime headers changed during gateway "
            "tool discovery; retry the lookup.",
        )

    async def get_tool(  # type: ignore[override]
        self,
        name: str,
    ) -> GatewayMCPTool:
        """Look up a single tool by upstream name and wrap it.

        If the gateway filtered the cached list, a direct lookup can still
        resolve a hidden tool by requesting the unfiltered descriptors.

        Raises:
            `ValueError`:
                No tool with that upstream name exists on the gateway.
        """
        self._require_enabled()
        if self._cached_tools is None:
            await self.list_raw_tools()
        for raw in self._cached_tools or []:
            if raw.name == name:
                return self._wrap_tool(raw)
        if self._cached_tools_filtered:
            tools = await self._fetch_gateway_tools(
                require_catalog=False,
                include_disabled=True,
            )
            for raw in tools:
                if raw.name == name:
                    return self._wrap_tool(raw)
        raise ValueError(
            f"Tool {name!r} not found in MCP {self.name!r}.",
        )

    # ── helpers ───────────────────────────────────────────────────

    def _require_registration(self, generation: int) -> None:
        """Reject tools and discovery responses from expired registrations."""
        if (
            not self.is_connected
            or generation != self._registration_generation
        ):
            raise RuntimeError(
                f"The gateway registration for MCP {self.name!r} "
                "is no longer active. Refresh the tool list.",
            )

    def _wrap_tool(self, tool: mcp.types.Tool) -> GatewayMCPTool:
        """Build a :class:`GatewayMCPTool` bound to this client's
        gateway facade.
        """
        assert self._gateway is not None
        generation = self._registration_generation
        headers = self._runtime_headers_generation

        def current_version() -> tuple:
            return self._dispatch_version(
                tool,
                self._remote_definitions.get(tool.name),
            )

        version = current_version()

        def check_registration() -> None:
            self._require_registration(generation)
            self._require_enabled()
            if headers != self._runtime_headers_generation:
                raise RuntimeError("Gateway headers changed. Refresh tools.")
            if current_version() != version:
                raise RuntimeError("Gateway tool changed. Refresh tools.")

        wrapper = GatewayMCPTool(
            mcp_name=self.name,
            tool=tool,
            gateway=self._gateway,
            agent_id=self._agent_id,
            session_id=self._session_id,
            trust_annotations=self.trust_annotations,
            check_enabled=check_registration,
            registration_id=self._registration_id,
        )
        # pylint: disable-next=protected-access
        wrapper._mcp_client = self
        # pylint: disable-next=protected-access
        wrapper._expected_identity = self._remote_identity
        # pylint: disable-next=protected-access
        wrapper._expected_definition = self._remote_definitions.get(tool.name)
        return wrapper


# ── workspace-side facade ──────────────────────────────────────────


class GatewayClient:
    """Workspace-side facade over the in-sandbox MCP gateway.

    Every method dispatches through :meth:`exec_request`, which in
    turn drives :meth:`BackendBase.exec_shell` on the workspace's
    backend so the network call always happens **inside** the sandbox.
    No host port mapping or HTTPS proxy is required.
    """

    def __init__(
        self,
        backend: "BackendBase",
        gateway_port: int,
        *,
        timeout: float | None = None,
        inline_limit: int = BODY_INLINE_LIMIT,
        tmp_dir: str = SANDBOX_TMP_DIR,
        gateway_log_path: str | None = None,
        auth_token: str | None = None,
        instance_nonce: str | None = None,
    ) -> None:
        """Build a workspace-side gateway facade.

        Args:
            backend (`BackendBase`):
                Workspace backend; every request runs as
                ``backend.exec_shell([...])`` inside the sandbox.
            gateway_port (`int`):
                TCP port the gateway listens on inside the sandbox.
                The shim dials ``http://127.0.0.1:<gateway_port>``.
            timeout (`float | None`, defaults to `None`):
                Per-request timeout forwarded to
                :meth:`BackendBase.exec_shell`; ``None`` waits
                indefinitely.
            inline_limit (`int`, defaults to `BODY_INLINE_LIMIT`):
                Response bodies above this size spill through a sandbox
                tempfile rather than base64-inline through stdout.
            tmp_dir (`str`, defaults to `SANDBOX_TMP_DIR`):
                Sandbox directory for request/response tempfiles. Must
                be writable by the gateway process.
            gateway_log_path (`str | None`, defaults to `None`):
                Sandbox-side path of the gateway's stdout/stderr log
                file. When set, :meth:`exec_request` failures trigger
                a ``/health`` probe and — if the gateway is
                unreachable — a tail of this log is emitted at
                ``ERROR`` level to help diagnose crashes.
            auth_token (`str | None`, defaults to `None`):
                Optional bearer token forwarded to the gateway by the
                in-sandbox shim.
            instance_nonce (`str | None`, defaults to `None`):
                Optional nonce expected from ``/health``. Used by shared
                network backends to make sure the probed port belongs to the
                gateway process that was just launched before sending auth.
        """
        self.backend = backend
        self.gateway_port = gateway_port
        self.timeout = timeout
        self.inline_limit = inline_limit
        self.tmp_dir = tmp_dir
        self.gateway_log_path = gateway_log_path
        self.auth_token = auth_token
        self.instance_nonce = instance_nonce
        # Health-probe timeout is kept short so the diagnostic path adds
        # little latency to the failing request. It only runs on the
        # error path, never on the hot path.
        self._health_probe_timeout: float = 5.0
        # Number of bytes of the gateway log to tail into the error
        # log on unreachable-gateway diagnosis.
        self._log_tail_bytes: int = 4000

    async def health(self) -> bool:
        """Probe ``/health``.
        any other outcome (shim transport failure, non-200) → ``False``.
        With no expected ``instance_nonce``, HTTP 200 means healthy. When a
        nonce is configured, the response must be a JSON object containing the
        matching ``instance_nonce``. Transport failures, non-200 responses,
        malformed JSON, non-object JSON, and nonce mismatches return
        ``False``.

        The ``/health`` path is treated specially by
        :meth:`exec_request` — it never triggers the failure
        diagnostic, so a dead gateway does not recursively probe
        itself.
        """
        try:
            status, body = await self.exec_request(
                "GET",
                "/health",
                include_auth=False,
            )
        except Exception:
            return False
        if status != 200:
            return False
        if self.instance_nonce is None:
            return True
        try:
            payload = json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return False
        if not isinstance(payload, dict):
            return False
        nonce = payload.get("instance_nonce")
        return (
            isinstance(nonce, str)
            and nonce.isascii()
            and self.instance_nonce.isascii()
            and secrets.compare_digest(nonce, self.instance_nonce)
        )

    async def list_mcps(
        self,
        agent_id: str = "",
        session_id: str = "",
    ) -> list[GatewayMCPClient]:
        """Fetch MCPs the gateway is serving for one agent/session.

        Returned clients are marked already-connected (via
        :meth:`GatewayMCPClient.attach`) — the gateway is already
        maintaining their upstream sessions.

        Args:
            agent_id (`str`, defaults to ``""``):
                The agent whose MCP clients to fetch.
            session_id (`str`, defaults to ``""``):
                The session whose MCP clients to fetch.

        Raises:
            `RuntimeError`:
                Gateway returned non-2xx.
        """
        status, body = await self.exec_request(
            "GET",
            "/mcps",
            params={"agent_id": agent_id, "session_id": session_id},
        )
        if status >= 400:
            raise RuntimeError(
                f"gateway failed to list MCPs: {_safe_detail(status, body)}",
            )
        specs = json.loads(body)
        return [
            self.make_client(
                spec,
                agent_id=agent_id,
                session_id=session_id,
                connected=True,
            )
            for spec in specs
        ]

    def make_client(
        self,
        spec: dict[str, Any],
        *,
        agent_id: str = "",
        session_id: str = "",
        connected: bool = False,
    ) -> GatewayMCPClient:
        """Build a :class:`GatewayMCPClient` wired to this gateway.

        Args:
            spec (`dict[str, Any]`):
                ``MCPClient.model_dump(mode="json")`` payload — either
                from ``GET /mcps`` or from user input via ``add_mcp``.
            agent_id (`str`, defaults to ``""``):
                The agent this MCP client belongs to.
            session_id (`str`, defaults to ``""``):
                The session this MCP client belongs to.
            connected (`bool`, defaults to `False`):
                Mark the client as already-connected. Set by
                :meth:`list_mcps`; leave ``False`` when the caller will
                ``await client.connect()`` itself.
        """
        client = GatewayMCPClient.model_validate(spec)
        client.attach(
            self,
            agent_id=agent_id,
            session_id=session_id,
            connected=connected,
            registration_id=spec.get("registration_id") if connected else None,
        )
        return client

    async def aclose(self) -> None:
        """No-op kept for API parity — the transport holds no host-side
        resources, but callers keep their shutdown idiom.
        """
        return

    # ── transport ─────────────────────────────────────────────────

    async def exec_request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        body: Any = None,
        include_auth: bool = True,
    ) -> tuple[int, bytes]:
        """Relay one HTTP request through the sandbox.

        Writes ``body`` (if any) to a sandbox tempfile, runs
        ``python3 -c <SHIM_SCRIPT> ...`` inside the sandbox via
        :meth:`BackendBase.exec_shell`, and parses the JSON envelope
        the shim prints on stdout. Inline bodies are base64-decoded;
        oversized bodies are pulled back through ``body_file``. Request
        and response tempfiles are best-effort cleaned up.

        On any failure — shim non-zero exit, non-JSON stdout, or
        ``status == -1`` transport error — a self-diagnostic step
        probes ``/health`` and, if the gateway is unreachable, tails
        :attr:`gateway_log_path` at ``ERROR`` level so the real crash
        cause reaches the host log stream. The original exception is
        always re-raised so the caller's error contract is unchanged.
        The ``/health`` path itself skips diagnosis to avoid recursing
        on a dead gateway.

        Args:
            method (`str`):
                HTTP verb (``GET`` / ``POST`` / ``DELETE``).
            path (`str`):
                Path-only URL, e.g. ``/mcps/<name>/tools/<tool>``.
            params (`dict[str, str] | None`, optional):
                Query parameters, URL-encoded onto ``path``. Ids can
                contain arbitrary characters, so callers must pass
                them here rather than formatting them into ``path``.
            body (`Any`, optional):
                JSON-serializable request body; ``None`` for no body.
            include_auth (`bool`, defaults to `True`):
                Whether to send the configured bearer token to the shim.
                Health probes set this to ``False`` so a port-race cannot
                leak the token to a process that is not the gateway.

        Returns:
            `tuple[int, bytes]`:
                Status code + raw response bytes (callers decode).

        Raises:
            `RuntimeError`:
                Shim crash (non-zero exit / non-JSON stdout) or
                transport failure (``status == -1``).
        """
        path = f"{path}?{urlencode(params)}" if params else path
        body_file = ""
        wrote_body_file: str | None = None
        if body is not None:
            body_file = f"{self.tmp_dir}/{uuid.uuid4().hex}.json"
            wrote_body_file = body_file
            await self.backend.write_file(
                body_file,
                json.dumps(body, ensure_ascii=False).encode("utf-8"),
            )

        try:
            try:
                result: "ExecResult" = await self.backend.exec_shell(
                    [
                        "python3",
                        "-c",
                        SHIM_SCRIPT,
                        method,
                        f"http://127.0.0.1:{self.gateway_port}{path}",
                        body_file,
                        str(self.inline_limit),
                        self.tmp_dir,
                        (self.auth_token or "") if include_auth else "",
                    ],
                    timeout=self.timeout,
                )
            finally:
                if wrote_body_file is not None:
                    try:
                        await self.backend.delete_path(wrote_body_file)
                    except Exception:
                        pass

            if result.exit_code != 0:
                raise RuntimeError(
                    f"gateway shim exited with {result.exit_code}: "
                    f"{result.stderr.decode(errors='replace')[:500]}",
                )

            try:
                env = json.loads(result.stdout)
            except Exception as e:
                raise RuntimeError(
                    "gateway shim produced non-JSON stdout: "
                    f"{result.stdout[:200]!r}",
                ) from e

            status = int(env["status"])
            if status == -1:
                raise RuntimeError(
                    "gateway request failed: "
                    f"{env.get('error', 'unknown error')}",
                )

            if "body_file" in env:
                spilled = env["body_file"]
                body_bytes = await self.backend.read_file(spilled)
                try:
                    await self.backend.delete_path(spilled)
                except Exception:
                    pass
            else:
                body_bytes = base64.b64decode(env.get("body", ""))

            return status, body_bytes
        except Exception as exc:
            # ``/health`` never triggers diagnosis — otherwise a dead
            # gateway would recursively probe itself.
            if path != "/health":
                await self._diagnose_failure(method, path, exc)
            raise

    async def _diagnose_failure(
        self,
        method: str,
        path: str,
        exc: BaseException,
    ) -> None:
        """Best-effort post-failure diagnostic invoked by
        :meth:`exec_request` on any request failure.

        Probes ``/health`` (via :meth:`health`, which short-circuits
        the diagnostic path); if the gateway does not answer, emits
        the tail of :attr:`gateway_log_path` at ``ERROR`` level so the
        real crash cause reaches the host log stream. Every step is
        guarded — diagnosis must never raise, so the caller's original
        exception is always the one that surfaces.

        Args:
            method (`str`):
                HTTP verb of the failed request (for log context).
            path (`str`):
                Path of the failed request (for log context).
            exc (`BaseException`):
                Original exception raised by the shim call (for log
                context; not re-raised here).
        """
        try:
            healthy = await self.health()
        except Exception:  # pragma: no cover — defensive
            healthy = False

        if healthy:
            # Gateway is up — the failure came from the request itself
            # (bad payload, upstream MCP error, etc.). Original error
            # is enough context.
            return

        logger.error(
            "Gateway unreachable during %s %s: %s. Probing /health failed. "
            "Attempting to tail gateway log at %r ...",
            method,
            path,
            exc,
            self.gateway_log_path,
        )

        if self.gateway_log_path is None:
            return

        try:
            log_bytes = await self.backend.read_file(self.gateway_log_path)
        except Exception as read_exc:  # noqa: BLE001
            logger.error(
                "Failed to read gateway log at %r: %s",
                self.gateway_log_path,
                read_exc,
            )
            return

        tail = log_bytes[-self._log_tail_bytes :].decode(errors="replace")
        logger.error(
            "Gateway log tail (last %d bytes of %r):\n%s",
            len(tail),
            self.gateway_log_path,
            tail,
        )


# ── module-private utilities ───────────────────────────────────────


def _safe_detail(status: int, body: bytes) -> str:
    """Best-effort ``HTTP <status>: <detail>`` string from a gateway
    error response — tolerates non-JSON, missing ``detail``, etc.
    """
    try:
        data = json.loads(body)
    except Exception:
        return f"HTTP {status}: {body[:200].decode(errors='replace')}"
    if isinstance(data, dict) and "detail" in data:
        return f"HTTP {status}: {data['detail']}"
    return f"HTTP {status}: {str(data)[:200]}"
