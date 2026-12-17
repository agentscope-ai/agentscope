# -*- coding: utf-8 -*-
"""Unified MCP client implementation for AgentScope."""
import asyncio
import hashlib
import json
import math
import re
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    asynccontextmanager,
)
from typing import Any, AsyncGenerator, ClassVar, TYPE_CHECKING
from urllib.parse import urlsplit

import anyio
import httpx2
import mcp.types
from mcp import Client as SDKClient, stdio_client, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.streamable_http import (
    create_mcp_http_client,
    streamable_http_client,
)
from pydantic import Field, BaseModel, PrivateAttr

from ._config import (
    DEFAULT_HTTP_TIMEOUT,
    HttpMCPConfig,
    MCPToolSummary,
    StdioMCPConfig,
)
from ._utils import build_mcp_tool_name
from .._logging import logger

if TYPE_CHECKING:
    from ..tool import MCPTool, ToolBase
else:
    MCPTool = Any
    ToolBase = Any


class _HTTPSessionCleanupTimeout(TimeoutError):
    """A DELETE timeout, chained from any operation that triggered teardown."""


class _CatalogInvalidated(RuntimeError):
    """The listing was invalidated before the caller could consume it."""


def _header_items(headers: httpx2.Headers) -> list[tuple[str, str]]:
    """Sort normalized names while keeping duplicate values in wire order."""
    return sorted(headers.multi_items(), key=lambda item: item[0])


def _http_digest(url: str, headers: httpx2.Headers) -> bytes:
    """Keep URLs and header values out of the catalog version."""
    data = json.dumps((url, _header_items(headers)))
    return hashlib.sha256(data.encode()).digest()


class MCPClient(BaseModel):
    """The unified MCP client in AgentScope.

    This class provides a unified interface for MCP connections, handling both
    stateful (persistent) and stateless (ephemeral) connections.

    - Stateful: Requires explicit connect() and close(), maintains a client.
      Reconnect after editing the HTTP URL or static headers. Runtime
      headers can be updated on a live connection.
    - Stateless: No connect() needed, creates a temporary client per call

    Private attributes:
    - _client: The connected MCP SDK client for stateful connections
    - _lifecycle_task: Owns the stateful client context from enter to exit
    - _close_requested: Signals the lifecycle task to exit the client context
    - _handshake_scope: Interrupts SDK entry while respecting cleanup shields
    - _is_connected: Connection state flag
    - _cached_tools: Cached list of tools, invalidated when runtime headers
      change or the server announces a tools/list_changed notification
    - _http_client: The live HTTP client, while one is open
    - _static_headers: Its headers before any runtime override
    - _runtime_headers: See :meth:`set_runtime_headers`

    Example:

    .. code-block:: python

        # Stateful connection (STDIO or HTTP)
        client = MCPClient(
            name="file_system",
            is_stateful=True,
            mcp_config=StdioMCPConfig(
                command="mcp-server-filesystem"
            )
        )
        await client.connect()
        tools = await client.list_tools()
        await client.close()

        # Stateless connection (HTTP only)
        client = MCPClient(
            name="weather_search",
            is_stateful=False,
            mcp_config=HttpMCPConfig(
                url="https://api.weather.com/mcp"
            )
        )
        # No connect() needed
        tools = await client.list_tools()

    """

    # httpx2 derives these from the request URL and body with setdefault,
    # so a client-level value silently wins and breaks routing or framing.
    # The headers MCP itself sends are set per request and need no guard.
    _RESERVED_HEADERS: ClassVar[frozenset[str]] = frozenset(
        {"connection", "content-length", "host", "transfer-encoding"},
    )
    # RFC 7230 token, and a field value of visible ASCII plus tab.
    _HEADER_NAME: ClassVar[re.Pattern[str]] = re.compile(
        r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+",
    )
    _HEADER_VALUE: ClassVar[re.Pattern[str]] = re.compile(r"[\t\x20-\x7e]*")

    name: str = Field(
        title="MCP Name",
        description="The MCP name.",
    )

    is_stateful: bool = Field(
        title="Stateful",
        description=(
            "Whether this is a stateful connection that requires explicit "
            "connect() and close(). STDIO MCP must be stateful. HTTP MCP "
            "can be either stateful or stateless."
        ),
    )

    mcp_config: StdioMCPConfig | HttpMCPConfig = Field(
        discriminator="type",
        title="MCP Config",
        description="The MCP server configuration.",
    )

    enabled: bool = True
    """Whether this server is available for discovery and new tool calls."""

    enable_tools: list[str] | None = None
    """The tools enabled in this MCP, which will be returned in the
    `list_tools` function. If `None`, all tools from the MCP server will be
    returned."""

    disable_tools: list[str] | None = None
    """The tools disabled in this MCP, which will be filtered out in the
    `list_tools` function."""

    execution_timeout: float | None = None
    """SDK read timeout in seconds. For stateful Streamable HTTP, time
    waiting for a header update is deducted from this budget."""

    stream_progress: bool = Field(
        default=False,
        description=(
            "Whether local tools return a progress/result stream instead of "
            "the final ToolChunk. Sandbox gateway tools return final results "
            "only."
        ),
    )

    trust_annotations: bool = Field(
        default=True,
        title="Trust Tool Annotations",
        description=(
            "Whether to trust the tool annotations reported by this MCP "
            "server. If true, a tool annotated with 'readOnlyHint' is "
            "treated as read-only and auto-allowed by the permission engine "
            "in every mode. Annotations are self-reported by the server, so "
            "disable this for servers you do not fully trust."
        ),
    )

    # Private attributes
    _client: SDKClient | None = PrivateAttr(default=None)
    _lifecycle_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _close_requested: asyncio.Event | None = PrivateAttr(default=None)
    _handshake_scope: anyio.CancelScope | None = PrivateAttr(default=None)
    _is_connected: bool = PrivateAttr(default=False)
    _cached_tools: list[mcp.types.Tool] | None = PrivateAttr(default=None)
    _catalog_request_scope: tuple | None = PrivateAttr(default=None)
    _connected_http_identity: bytes | None = PrivateAttr(default=None)
    _catalog_digest: bytes | None = PrivateAttr(default=None)
    _catalog_revision: int = PrivateAttr(default=0)
    _tool_list_generation: int = PrivateAttr(default=0)
    _runtime_headers_generation: int = PrivateAttr(default=0)
    _discovery_task: asyncio.Task[bool] | None = PrivateAttr(
        default=None,
    )
    _discovery_waiters: int = PrivateAttr(default=0)
    _http_client: httpx2.AsyncClient | None = PrivateAttr(default=None)
    _static_headers: httpx2.Headers | None = PrivateAttr(default=None)
    _runtime_headers: dict[str, str] = PrivateAttr(default_factory=dict)
    _header_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)
    _active_calls: int = PrivateAttr(default=0)
    _calls_drained: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    @property
    def _is_builtin_client(self) -> bool:
        """Only built-in listings return immediately after wrapping tools."""
        return type(self) is MCPClient

    @property
    def uses_standard_tool_names(self) -> bool:
        """Whether every listing uses only names prefixed with ``mcp__``.

        An active group with an untrusted namespace serializes the whole
        batch, including local tools. Override this property to return True
        only if no listing can ever alias a name outside that prefix.
        This guarantee is independent of catalog reuse.
        """
        return self._is_builtin_client

    @property
    def tool_catalog_version(self) -> tuple[tuple, int] | None:
        """Return the discovery scope and revision, or None to skip reuse.

        Subclasses default to None, so each registration and schema query
        discovers tools independently. To opt in, cover all state affecting
        visibility, names and schemas with immutable version values.
        A subclass must return tools for the reported version. A change
        to either scope or revision during a custom listing triggers one
        retry, even when the listing itself published the new revision.
        For example, an async audit hook may yield after collecting tools,
        allowing another caller to publish a newer catalog. Keep the default
        if the hook cannot provide a stable version on retry.
        """
        if not self._is_builtin_client:
            return None
        return self._discovery_scope, self._catalog_revision

    @property
    def _http_identity(self) -> bytes | None:
        """Track HTTP identity without exposing URLs or header values."""
        config = self.mcp_config
        if not isinstance(config, HttpMCPConfig):
            return None
        return _http_digest(config.url, httpx2.Headers(config.headers))

    @property
    def _confirmation_identity(self) -> str:
        """Identify the effective destination across client reconstruction."""
        config = self.mcp_config
        if isinstance(config, HttpMCPConfig):
            headers = httpx2.Headers(config.headers)
            headers.update(self._runtime_headers)
            return _http_digest(config.url, headers).hex()
        data = json.dumps(config.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    @property
    def _request_scope(self) -> tuple:
        """Identify the configuration used to issue a discovery request."""
        static = self._http_identity
        effective = static
        config = self.mcp_config
        if self._runtime_headers and isinstance(config, HttpMCPConfig):
            # Clearing an equivalent override need not change the generation,
            # but a later static edit can expose a different tenant.
            headers = httpx2.Headers(config.headers)
            headers.update(self._runtime_headers)
            effective = _http_digest(config.url, headers)
        return (
            self.is_stateful,
            self._runtime_headers_generation,
            static,
            effective,
        )

    @property
    def _discovery_scope(self) -> tuple:
        """Identify invalidations that may occur during a listing."""
        return (
            self.name,
            self._tool_list_generation,
            self._request_scope,
            self.is_connected,
            self.enabled,
            self.trust_annotations,
            None if self.enable_tools is None else tuple(self.enable_tools),
            tuple(self.disable_tools or ()),
        )

    def _invalidate_tool_list(self) -> None:
        """Invalidate cached tools, in-flight requests and snapshots."""
        self._tool_list_generation += 1
        self._cached_tools = None

    def _publish_tools(
        self,
        tools: list[mcp.types.Tool],
        request_scope: tuple | None = None,
    ) -> None:
        """Publish the catalog and the identity used to retrieve it."""
        # Duplicate names can disagree on schemas and permission hints.
        # Invalidate earlier wrappers before rejecting the entire catalog.
        seen: set[str] = set()
        for tool in tools:
            if tool.name in seen:
                self._invalidate_tool_list()
                raise RuntimeError(
                    f"MCP {self.name!r} returned duplicate tool name "
                    f"{tool.name!r}.",
                )
            seen.add(tool.name)

        # Raw listings share mutable descriptors. Compare against the last
        # publication, preserving JSON types even when True == 1 in Python.
        # Canonicalize only the digest, preserving the server's list order.
        catalog = json.dumps(
            [
                t.model_dump(mode="json", by_alias=True)
                for t in sorted(tools, key=lambda item: item.name)
            ],
            sort_keys=True,
        )
        digest = hashlib.sha256(catalog.encode()).digest()
        if self._cached_tools is None or digest != self._catalog_digest:
            self._catalog_revision += 1
        self._catalog_digest = digest
        self._catalog_request_scope = request_scope
        self._cached_tools = tools

    def _current_catalog(self) -> list[mcp.types.Tool] | None:
        """Reject direct-client catalogs fetched under another identity."""
        scope = self._catalog_request_scope
        if scope is not None and scope != self._request_scope:
            return None
        return self._cached_tools

    @property
    def registration_pending(self) -> bool:
        """Whether an unacknowledged remote registration needs recovery."""
        return False

    @property
    def is_connected(self) -> bool:
        """Whether the client is currently connected.

        Returns:
            True if connected, False otherwise.
        """
        return self._is_connected

    def model_post_init(self, __context: Any) -> None:
        """Validate configuration and initialize client."""
        # MCP name is used to compose model-facing tool names
        # (mcp__{name}__{tool}), which must match ^[a-zA-Z0-9_-]+$.
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name):
            raise ValueError(
                f"MCPClient name '{self.name}' contains characters not "
                f"allowed by LLM providers (only [a-zA-Z0-9_-] are "
                f"permitted). Please rename it.",
            )

        # STDIO MCP must be stateful
        if self.mcp_config.type == "stdio_mcp" and not self.is_stateful:
            raise ValueError(
                "STDIO MCP must be stateful (is_stateful=True).",
            )

        # Check arguments for self.enable_tools and disable_tools
        if self.enable_tools is not None:
            if not isinstance(self.enable_tools, list) or any(
                not isinstance(_, str) for _ in self.enable_tools
            ):
                raise ValueError(
                    "Enable tools should be a list of strings, but got "
                    f"{self.enable_tools}.",
                )

        if self.disable_tools is not None:
            if not isinstance(self.disable_tools, list) or any(
                not isinstance(_, str) for _ in self.disable_tools
            ):
                raise ValueError(
                    "Disable tools should be a list of strings, but got "
                    f"{self.disable_tools}.",
                )

        if self.enable_tools is not None and self.disable_tools is not None:
            intersection = set(self.enable_tools).intersection(
                set(self.disable_tools),
            )
            if len(intersection) != 0:
                raise ValueError(
                    f"The tools in enable_tools and disable_tools "
                    f"should not overlap, but got {intersection}.",
                )

    def _create_stdio_transport(
        self,
    ) -> AbstractAsyncContextManager[Any]:
        """Build a fresh stdio transport."""
        assert isinstance(self.mcp_config, StdioMCPConfig)
        config = self.mcp_config
        return stdio_client(
            StdioServerParameters(
                command=config.command,
                args=config.args or [],
                env=config.env,
                cwd=str(config.cwd) if config.cwd else None,
                encoding="utf-8",
                encoding_error_handler=config.encoding_error_handler,
            ),
        )

    def _create_sdk_client(self) -> SDKClient:
        """Build an MCP 2.x client with automatic protocol negotiation."""
        if self.mcp_config.type == "stdio_mcp":
            transport = self._create_stdio_transport()
        else:
            transport = self._create_http_client()
        return SDKClient(
            transport,
            mode="auto",
            message_handler=self._handle_server_message,
        )

    async def _handle_server_message(self, message: Any) -> None:
        """Watch server notifications for tool-list changes.

        An MCP server may add, remove, or update tools while the
        connection is alive, announcing each change with a
        ``notifications/tools/list_changed`` notification. The MCP
        SDK's response cache evicts the matching entry on its own, but
        the tool descriptors cached in ``_cached_tools`` are a second
        copy that only this class can invalidate. Dropping it here
        makes the next :meth:`get_tool` / :meth:`list_tools` call
        re-resolve against the live server instead of serving schemas
        from a connection that no longer matches them.
        """
        if isinstance(message, mcp.types.ToolListChangedNotification):
            self._invalidate_tool_list()

    def _create_http_client(
        self,
    ) -> AbstractAsyncContextManager[Any]:
        """Create an HTTP MCP transport (SSE or Streamable HTTP)."""
        # Transport entry may be deferred until after configuration edits.
        config = self.mcp_config.model_copy(deep=True)
        assert isinstance(config, HttpMCPConfig)
        if self._is_sse:
            return sse_client(
                url=config.url,
                headers=config.headers,
                timeout=config.timeout,
            )

        return self._create_streamable_http_client(
            config,
            None if self.is_stateful else self._runtime_headers.copy(),
        )

    @property
    def _is_sse(self) -> bool:
        """Whether the configured URL points at the SSE transport. Only
        the path is inspected, so a query string (``/sse?key=...``) still
        resolves to SSE rather than falling through to streamable HTTP.
        """
        path = urlsplit(self.mcp_config.url).path
        return path.endswith("/sse") or path.endswith("/messages/")

    @asynccontextmanager
    async def _create_streamable_http_client(
        self,
        config: HttpMCPConfig,
        headers: dict[str, str] | None,
    ) -> AsyncGenerator[Any, None]:
        """Only a persistent session accepts live updates to its headers."""
        timeout = config.timeout
        cleanup_timeout = (
            timeout
            if timeout is not None and math.isfinite(timeout)
            else DEFAULT_HTTP_TIMEOUT
        )
        # Use the SDK factory to keep the transport's own client defaults
        client = create_mcp_http_client(
            headers=config.headers,
            timeout=httpx2.Timeout(timeout) if timeout is not None else None,
        )
        if headers is None:
            self._static_headers = httpx2.Headers(client.headers)
            self._http_client = client
            headers = self._runtime_headers
        client.headers.update(headers)

        session_scope = anyio.CancelScope()
        operation_error: Exception | None = None
        try:
            async with AsyncExitStack() as stack:
                # Keep local pool closure shielded after the DELETE deadline.
                client_scope = stack.enter_context(anyio.CancelScope())
                await stack.enter_async_context(client)
                stack.enter_context(session_scope)
                transport = await stack.enter_async_context(
                    streamable_http_client(url=config.url, http_client=client),
                )
                try:
                    yield transport
                except Exception as error:
                    operation_error = error
                    raise
                finally:
                    if self.is_stateful:
                        client_scope.shield = True
                        session_scope.deadline = (
                            anyio.current_time() + cleanup_timeout
                        )
        except asyncio.CancelledError:
            # A cancelled handshake can also leave the stack by cancellation
            # when the nested DELETE deadline expires.
            if not session_scope.cancel_called:
                raise
        finally:
            if self._http_client is client:
                self._http_client = None
                self._static_headers = None
        if session_scope.cancel_called:
            timeout_error = _HTTPSessionCleanupTimeout(
                f"MCP '{self.name}' HTTP session cleanup "
                f"timed out after {cleanup_timeout} seconds.",
            )
            if operation_error is not None:
                operation_error.add_note(str(timeout_error))
            raise timeout_error from operation_error

    def copy_for_session(self) -> "MCPClient":
        """Copy config and runtime headers into a disconnected client."""
        client = MCPClient.model_validate(self.model_dump(mode="json"))
        # pylint: disable-next=protected-access
        client._runtime_headers = self._runtime_headers.copy()
        return client

    @asynccontextmanager
    async def _session_call(
        self,
        timeout: float | None,
    ) -> AsyncGenerator[float | None, None]:
        """Share a stable header map until the SDK finishes the call."""
        # Readers hold the lock only for admission. A queued writer takes
        # precedence over later readers while it waits for earlier calls.
        async with asyncio.timeout(timeout) as budget:
            async with self._header_lock:
                self._active_calls += 1
                self._calls_drained.clear()
        try:
            deadline = budget.when()
            if deadline is not None:
                timeout = deadline - asyncio.get_running_loop().time()
                if timeout <= 0:
                    raise TimeoutError("Timed out waiting for MCP headers.")
            yield timeout
        finally:
            # No await here: even a cancelled call must release the writer.
            self._active_calls -= 1
            if not self._active_calls:
                self._calls_drained.set()

    async def set_runtime_headers(
        self,
        headers: dict[str, str],
    ) -> None:
        """Replace the headers sent with subsequent HTTP requests.

        The map is replaced rather than merged: an empty map drops all
        runtime overrides, so the static headers from :attr:`mcp_config`
        apply again. Runtime headers are live instance state, excluded
        from ``model_dump`` and workspace persistence.

        Changing the effective headers invalidates the tool catalog. The
        next lookup discovers fresh descriptors; already returned tools
        keep their original schemas. Discovery retries once if headers
        change while it is running, then raises ``RuntimeError`` if the
        retry is also invalidated.

        The update reaches the next outbound request without reconnecting.
        Two things it cannot reach: a call already under way, which keeps
        the snapshot it started with, and the long-lived GET stream of a
        Streamable HTTP session, whose headers are fixed when the stream
        is established. Headers MCP sends itself (``mcp-session-id``,
        ``content-type``, ...) are set per request and always win over
        the ones set here; the few httpx2 derives from the URL and body
        are rejected outright.

        Args:
            headers (`dict[str, str]`):
                The complete runtime header map. An empty dict clears it.

        Raises:
            `ValueError`:
                The client is not Streamable HTTP, or a header is
                invalid or owned by the HTTP layer.
        """
        if self.mcp_config.type != "http_mcp" or self._is_sse:
            raise ValueError(
                "Runtime headers require a Streamable HTTP MCP client.",
            )
        if not isinstance(headers, dict):
            raise ValueError("Runtime headers must be a dict.")

        # httpx2 accepts illegal names and CRLF in values, and only h11
        # rejects them mid-request, so validate before storing.
        for name, value in headers.items():
            if (
                not isinstance(name, str)
                or not isinstance(value, str)
                or not self._HEADER_NAME.fullmatch(name)
                or not self._HEADER_VALUE.fullmatch(value)
            ):
                raise ValueError(f"Runtime header {name!r} is invalid.")
            if name.lower() in self._RESERVED_HEADERS:
                raise ValueError(
                    f"Runtime header {name!r} is owned by the HTTP layer.",
                )

        # A stateful SDK call can issue requests on another task and retry
        # them. Do not replace its shared headers until it has completed.
        replacement = dict(headers)
        async with self._header_update():
            self._replace_runtime_headers(replacement)

    @asynccontextmanager
    async def _header_update(self) -> AsyncGenerator[None, None]:
        """Admit no new calls until existing readers drain and PUT ends."""
        async with self._header_lock:
            if self._active_calls:
                await self._calls_drained.wait()
            yield

    def _replace_runtime_headers(self, headers: dict[str, str]) -> None:
        """Apply a validated replacement to the current session."""
        static_headers = (
            self._static_headers
            if self._static_headers is not None
            else self.mcp_config.headers
        )
        previous = httpx2.Headers(static_headers)
        previous.update(self._runtime_headers)
        merged = httpx2.Headers(static_headers)
        merged.update(headers)
        changed = _header_items(previous) != _header_items(merged)

        self._runtime_headers = headers
        if self._http_client is not None:
            self._http_client.headers = merged
        if changed:
            self._runtime_headers_generation += 1
            self._cached_tools = None

    async def connect(self) -> None:
        """Connect to the MCP server (for stateful connections only).

        For stateless connections, this method does nothing.

        Raises:
            RuntimeError: If already connected, connecting, or closed during
                the handshake.
        """
        self._require_enabled()
        if not self.is_stateful:
            logger.debug(
                "Stateless MCP '%s' does not require explicit connect.",
                self.name,
            )
            return

        if self._is_connected:
            raise RuntimeError(
                f"MCP '{self.name}' is already connected. "
                "Call close() before reconnecting.",
            )
        if self._lifecycle_task is not None:
            raise RuntimeError(
                f"MCP '{self.name}' connection is already in progress.",
            )

        identity = self._http_identity
        client = self._create_sdk_client()
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[SDKClient] = loop.create_future()
        close_requested = asyncio.Event()
        handshake_scope = anyio.CancelScope()
        self._handshake_scope = handshake_scope
        lifecycle_task = asyncio.create_task(
            self._run_client_lifecycle(
                client,
                ready,
                close_requested,
                handshake_scope,
            ),
        )
        self._lifecycle_task = lifecycle_task
        self._close_requested = close_requested
        lifecycle_task.add_done_callback(self._on_lifecycle_done)

        try:
            # A close can cancel the task before it even enters the SDK.
            await asyncio.wait(
                (ready, lifecycle_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
        except asyncio.CancelledError:
            if not close_requested.is_set():
                close_requested.set()
                if not ready.done():
                    handshake_scope.cancel()
            # A cancelled AnyIO scope also cancels each subsequent wait.
            with anyio.CancelScope(shield=True):
                await asyncio.wait((lifecycle_task,))
            raise

        if lifecycle_task.done() and not lifecycle_task.cancelled():
            error = lifecycle_task.exception()
            if (
                isinstance(error, _HTTPSessionCleanupTimeout)
                and error.__cause__ is not None
            ):
                # Report the handshake failure to the caller starting it.
                raise error.__cause__
            lifecycle_task.result()  # Propagate the original handshake error.
        if close_requested.is_set():
            raise RuntimeError(
                f"MCP '{self.name}' was closed while connecting.",
            )
        if lifecycle_task.cancelled():
            raise asyncio.CancelledError
        self._client = ready.result()
        self._connected_http_identity = identity
        self._is_connected = True
        logger.info("MCP connected: %s", self.name)

    async def _run_client_lifecycle(
        self,
        client: SDKClient,
        ready: asyncio.Future[SDKClient],
        close_requested: asyncio.Event,
        handshake_scope: anyio.CancelScope,
    ) -> None:
        """Own one stateful client context from initialization to close."""
        if close_requested.is_set():
            return
        # Transport cleanup uses AnyIO shields during failed entry.
        # Cancelling this scope respects that shield, including during reap.
        with handshake_scope:
            async with client as connected_client:
                self._handshake_scope = None
                ready.set_result(connected_client)
                await close_requested.wait()

    def _on_lifecycle_done(self, task: asyncio.Task[None]) -> None:
        """Release ownership only after SDK teardown has finished."""
        error = None if task.cancelled() else task.exception()
        if self._lifecycle_task is task:
            if (
                error is not None
                and self._is_connected
                and self._close_requested is not None
                and not self._close_requested.is_set()
            ):
                logger.error(
                    "MCP '%s' transport failed after connecting.",
                    self.name,
                    exc_info=error,
                )
            self._client = None
            self._connected_http_identity = None
            self._lifecycle_task = None
            self._close_requested = None
            self._handshake_scope = None
            self._is_connected = False
            self._invalidate_tool_list()

    async def close(self, ignore_errors: bool = True) -> None:
        """Close the MCP connection (for stateful connections only).

        For stateless connections, this method does nothing.
        Closing during a handshake interrupts it and waits for cleanup.
        Overlapping closes only clear the connection they started closing,
        even if another caller reconnects after its close returns.

        Args:
            ignore_errors: Whether to ignore errors during cleanup.

        Raises:
            RuntimeError: If neither connected nor connecting.
            TimeoutError: If HTTP session cleanup exceeds its time limit and
                ``ignore_errors`` is false.
        """
        if not self.is_stateful:
            logger.debug(
                "Stateless MCP '%s' does not require explicit close.",
                self.name,
            )
            return

        lifecycle_task = self._lifecycle_task
        close_requested = self._close_requested
        handshake_scope = self._handshake_scope
        if lifecycle_task is None or close_requested is None:
            raise RuntimeError(
                f"MCP '{self.name}' is not connected. Call connect() first.",
            )

        if not close_requested.is_set():
            close_requested.set()
            if handshake_scope is not None:
                handshake_scope.cancel()

        # A cancelled waiter must not interrupt another task's SDK cleanup.
        await asyncio.wait((lifecycle_task,))
        try:
            lifecycle_task.result()
        except Exception as error:
            if not ignore_errors:
                raise
            logger.warning("Error closing MCP '%s': %s", self.name, error)
        logger.info("MCP closed: %s", self.name)

    def _get_client_gen(self) -> AbstractAsyncContextManager[Any]:
        """Build a fresh MCP SDK client for a stateless operation."""
        return self._create_sdk_client()

    async def list_raw_tools(self) -> list[mcp.types.Tool]:
        """List available tools from the MCP server in raw
        :class:`mcp.types.Tool` form, applying ``enable_tools`` and
        ``disable_tools`` filtering.

        All pages are fetched in the same session. The full (unfiltered)
        tool list is cached on ``_cached_tools`` only after every page
        succeeds, so :meth:`get_tool` can resolve filtered-out names too.
        Repeated names across the full catalog invalidate the old listing
        and raise ``RuntimeError`` before local filtering.

        Returns:
            `list[mcp.types.Tool]`:
                Raw MCP tool descriptors after filtering.

        Raises:
            RuntimeError: If not connected (for stateful connections), or
                if notifications or runtime-header changes invalidate both
                discovery attempts.
        """
        tools = await self.list_all_raw_tools()
        return [tool for tool in tools if self.is_tool_enabled(tool.name)]

    async def list_all_raw_tools(self) -> list[mcp.types.Tool]:
        """List every tool without applying client-side filters.

        Returns:
            `list[mcp.types.Tool]`:
                A shallow copy of the tools reported by the MCP server.

        Raises:
            RuntimeError: If not connected (for stateful connections).
        """
        if not self.enabled:
            return []
        return list(await self._discover_tools())

    def _require_enabled(self) -> None:
        """Reject a new operation on a paused MCP client."""
        if not self.enabled:
            raise RuntimeError(f"MCP {self.name!r} is disabled.")

    def get_model_tool_name(self, name: str) -> str:
        """Return the name advertised to the model for a raw tool."""
        return build_mcp_tool_name(self.name, name)

    def summarize_tools(
        self,
        tools: list[mcp.types.Tool],
    ) -> list[MCPToolSummary]:
        """Keep display names and descriptions without executable schemas."""
        return [
            MCPToolSummary(
                name=self.get_model_tool_name(tool.name),
                raw_name=tool.name,
                description=tool.description or "",
            )
            for tool in tools
        ]

    def cached_tool_summaries(self) -> list[MCPToolSummary] | None:
        """Read tools already discovered by the agent without doing I/O."""
        tools = self._current_catalog()
        if tools is None:
            return None
        return self.summarize_tools(tools)

    def is_tool_enabled(self, name: str) -> bool:
        """Return whether a raw MCP tool name passes current filters."""
        return self.enabled and self.is_tool_selected(name)

    def is_tool_selected(self, name: str) -> bool:
        """Return the saved tool selection even when the server is paused."""
        enable_tools = self.enable_tools
        disable_tools = self.disable_tools
        enabled = enable_tools is None or name in enable_tools
        disabled = disable_tools is not None and name in disable_tools
        return enabled and not disabled

    def set_tool_enabled(self, name: str, enabled: bool) -> None:
        """Update the effective state of one raw MCP tool name.

        Args:
            name (`str`):
                The raw name reported by the MCP server.
            enabled (`bool`):
                Whether the tool should be available.
        """
        enable_tools = (
            None if self.enable_tools is None else list(self.enable_tools)
        )
        disable_tools = (
            [] if self.disable_tools is None else list(self.disable_tools)
        )

        if enable_tools is None:
            if enabled:
                disable_tools = [
                    tool for tool in disable_tools if tool != name
                ]
            elif name not in disable_tools:
                disable_tools.append(name)
        else:
            if enabled and name not in enable_tools:
                enable_tools.append(name)
            elif not enabled:
                enable_tools = [tool for tool in enable_tools if tool != name]
            disable_tools = [tool for tool in disable_tools if tool != name]

        self.enable_tools = enable_tools
        self.disable_tools = disable_tools or None

    async def _discover_tools(self) -> list[mcp.types.Tool]:
        """Retry once across both fetching and resuming a shared lookup."""
        for _ in range(2):
            if self.is_stateful:
                published = await self._fetch_tools()
            else:
                published = await self._wait_for_discovery()
            if published:
                # A peer may have refreshed the catalog before we resumed.
                tools = self._current_catalog()
                if tools is not None:
                    return tools
                if self._cached_tools is None:
                    break
        raise _CatalogInvalidated(
            f"MCP {self.name!r} tool list changed or was invalidated "
            "during discovery; retry the lookup.",
        )

    async def _wait_for_discovery(self) -> bool:
        """Share stateless discovery without sharing caller cancellation."""
        task = self._discovery_task
        if task is None or task.done():
            task = asyncio.create_task(self._fetch_tools())
            self._discovery_task = task
            self._discovery_waiters = 0
        self._discovery_waiters += 1
        try:
            return await asyncio.shield(task)
        finally:
            if self._discovery_task is task:
                self._discovery_waiters -= 1
                if self._discovery_waiters == 0:
                    self._discovery_task = None
                    if not task.done():
                        # No callers remain to use the temporary connection.
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
                    elif not task.cancelled():
                        task.exception()

    async def _fetch_tools(self) -> bool:
        """Publish one complete catalog if the request is still current."""
        # Cover connection entry too: another stateless operation may
        # own the live HTTP client while this transport is initializing.
        request_scope = self._request_scope
        if not self.is_stateful:
            async with self._get_client_gen() as client:
                generation = self._tool_list_generation
                tools = await self._list_all_tools(
                    client,
                    generation,
                    request_scope,
                )
        else:
            self._validate_connection()
            if self._connected_http_identity != request_scope[2]:
                raise RuntimeError(
                    f"MCP {self.name!r} HTTP configuration changed. "
                    "Reconnect before discovering tools.",
                )
            generation = self._tool_list_generation
            tools = await self._list_all_tools(
                self._client,
                generation,
                request_scope,
            )
        if tools is not None and self._discovery_is_current(
            generation,
            request_scope,
        ):
            self._publish_tools(tools, request_scope)
            return True
        return False

    def _discovery_is_current(
        self,
        generation: int,
        request_scope: tuple,
    ) -> bool:
        """Check that the tool list and request identity are unchanged."""
        return (
            generation == self._tool_list_generation
            and request_scope == self._request_scope
        )

    async def _list_all_tools(
        self,
        client: SDKClient,
        generation: int,
        request_scope: tuple,
    ) -> list[mcp.types.Tool] | None:
        """Fetch all pages in one session, or return None if invalidated."""
        res = await client.list_tools(cache_mode="refresh")
        tools = list(res.tools)
        seen: set[str] = set()
        while res.next_cursor is not None:
            # A cursor belongs to the headers and catalog that produced it.
            if not self._discovery_is_current(generation, request_scope):
                return None
            cursor = res.next_cursor
            if cursor in seen:
                raise RuntimeError("MCP tools/list repeated a cursor.")
            seen.add(cursor)
            res = await client.list_tools(cursor=cursor, cache_mode="refresh")
            tools.extend(res.tools)
        return tools

    async def list_tools(self) -> list[ToolBase]:
        """List available tools from the MCP server as wrapped
        :class:`ToolBase` instances. If `enable_tools` and `disable_tools`
        are not `None` in the constructor, the returned tools will be
        filtered accordingly.

        Returns:
            `list[ToolBase]`:
                List of available MCP tools.

        Raises:
            RuntimeError: If not connected (for stateful connections).
        """
        raw_tools = await self.list_raw_tools()
        tools: list[ToolBase]
        if type(self) is MCPClient:
            # Wrap this validated response directly. Looking up each name
            # again would rehash the request identity for every tool.
            tools = [self._wrap_direct_tool(tool) for tool in raw_tools]
        else:
            tools = [await self.get_tool(raw.name) for raw in raw_tools]
        # Check the exposed namespace here. A sandbox forwards raw names
        # to the gateway, which applies a different aliasing scheme.
        names: set[str] = set()
        for tool in tools:
            if tool.name in names:
                self._invalidate_tool_list()
                raise RuntimeError(
                    f"MCP {self.name!r} returned conflicting tools for "
                    f"model name {tool.name!r}.",
                )
            names.add(tool.name)
        return tools

    async def get_tool(
        self,
        name: str,
    ) -> MCPTool:
        """Get a tool by name from the MCP server.

        The returned MCPTool object implements ToolProtocol and can be:
        - Called directly for its final result: `await tool(arg1=val1)`
        - Streamed when `stream_progress=True`:
          `async for chunk in await tool(arg1=val1)`
        - Registered to toolkit: `toolkit.register_tool(tool)`

        Args:
            name: The name of the tool function to get.

        Returns:
            A tool object that implements ToolProtocol.

        Raises:
            ValueError: If the tool is not found.
            RuntimeError: If not connected (for stateful connections).
        """
        self._require_enabled()
        tools = self._current_catalog()
        if tools is None:
            tools = await self._discover_tools()
            self._require_enabled()
        target_tool = next(
            (tool for tool in tools if tool.name == name),
            None,
        )
        if target_tool is None:
            raise ValueError(
                f"Tool {name!r} not found in MCP server {self.name!r}",
            )
        return self._wrap_direct_tool(target_tool)

    def _dispatch_version(
        self,
        tool: mcp.types.Tool,
        definition: str | None = None,
    ) -> tuple:
        """Track authorization changes while a call waits for a session."""
        return (
            self.name,
            self._tool_list_generation,
            definition or self._catalog_revision,
            self.trust_annotations,
            tool.name,
            self.is_tool_selected(tool.name),
            tool.annotations.read_only_hint if tool.annotations else None,
        )

    def _wrap_direct_tool(self, target_tool: mcp.types.Tool) -> MCPTool:
        """Bind a validated descriptor to the direct MCP transport."""
        # Avoid circular import by importing here
        from ..tool import MCPTool

        # Tool middleware may yield after Toolkit checked the wrapper.
        # Keep the identity that actually produced this descriptor.
        scope = self._catalog_request_scope
        version = self._dispatch_version(target_tool)
        session = self._client

        def check_identity() -> None:
            self._require_enabled()
            if (
                session is not self._client
                or version != self._dispatch_version(target_tool)
            ):
                raise RuntimeError("MCP tool changed. Refresh tools.")
            if scope is None:
                return
            stateful, generation, static, effective = scope
            current = self._request_scope
            # A runtime override can mask a static edit. Only a persistent
            # connection also depends on its original handshake headers.
            if (
                stateful != self.is_stateful
                or generation != self._runtime_headers_generation
                or (stateful and static != current[2])
                or effective != current[3]
            ):
                raise RuntimeError("MCP identity changed. Refresh tools.")

        # Create MCPTool based on stateful/stateless
        if not self.is_stateful:
            # Stateless: pass client generator
            wrapper = MCPTool(
                mcp_name=self.name,
                tool=target_tool,
                client_gen=self._get_client_gen,
                check_enabled=check_identity,
                timeout=self.execution_timeout,
                stream_progress=self.stream_progress,
                trust_annotations=self.trust_annotations,
            )
        else:
            # Stateful: pass session
            self._validate_connection()
            wrapper = MCPTool(
                mcp_name=self.name,
                tool=target_tool,
                session=self._client,
                check_enabled=check_identity,
                timeout=self.execution_timeout,
                stream_progress=self.stream_progress,
                trust_annotations=self.trust_annotations,
            )
            if isinstance(self.mcp_config, HttpMCPConfig) and not self._is_sse:
                # pylint: disable-next=protected-access
                wrapper._session_guard = self._session_call
        # pylint: disable-next=protected-access
        wrapper._mcp_client = self
        return wrapper

    def _validate_connection(self) -> None:
        """Validate connection state for stateful connections.

        Raises:
            RuntimeError: If not connected or session not initialized.
        """
        if not self._is_connected:
            raise RuntimeError(
                f"MCP '{self.name}' is not connected. "
                "Call connect() first.",
            )
        if not self._client:
            raise RuntimeError(
                f"MCP '{self.name}' client is not initialized. "
                "Call connect() first.",
            )
