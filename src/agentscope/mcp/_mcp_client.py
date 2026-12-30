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
from typing import Any, AsyncGenerator, Callable, ClassVar, TYPE_CHECKING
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
from ._stateful_http import StatefulToolHTTPClient
from .._logging import logger

if TYPE_CHECKING:
    from ..tool import MCPTool, ToolBase
else:
    MCPTool = Any
    ToolBase = Any


def _cleanup_timeout(timeout: float | None) -> float:
    """Keep cleanup finite even when HTTP requests have no deadline."""
    if timeout is None or not math.isfinite(timeout):
        return DEFAULT_HTTP_TIMEOUT
    return timeout


class _HTTPSessionCleanupTimeout(TimeoutError):
    """A DELETE timeout, chained from any operation that triggered teardown."""


class _StatelessToolConnection:  # pylint: disable=protected-access
    """A live stateless factory that can freeze one approved connection."""

    def __init__(self, client: "MCPClient") -> None:
        self.client = client

    def __call__(self) -> AbstractAsyncContextManager[Any]:
        return self.client._get_client_gen()

    def service_scope(self) -> bytes:
        """Identify the current endpoint and credentials for approval."""
        return self.client._approval_scope()

    def bind(self) -> Callable[[], SDKClient]:
        """Keep this invocation isolated from later URL and header changes."""
        client = self.client
        assert isinstance(client.mcp_config, HttpMCPConfig)
        config = client.mcp_config.model_copy(deep=True)
        headers = dict(client._runtime_headers)

        def connect() -> SDKClient:
            return SDKClient(
                client._create_http_client(config, headers),
                mode="auto",
                message_handler=client._handle_server_message,
            )

        return connect


class MCPClient(BaseModel):
    """The unified MCP client in AgentScope.

    This class provides a unified interface for MCP connections, handling both
    stateful (persistent) and stateless (ephemeral) connections.

    - Stateful: Requires explicit connect() and close(), maintains a client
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
    """The execution timeout in seconds for calling the tools from this MCP."""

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
    _tool_list_generation: int = PrivateAttr(default=0)
    _runtime_headers_generation: int = PrivateAttr(default=0)
    _discovery_task: asyncio.Task[list[mcp.types.Tool]] | None = PrivateAttr(
        default=None,
    )
    _discovery_waiters: int = PrivateAttr(default=0)
    _http_client: httpx2.AsyncClient | None = PrivateAttr(default=None)
    _static_headers: httpx2.Headers | None = PrivateAttr(default=None)
    _runtime_headers: dict[str, str] = PrivateAttr(default_factory=dict)

    @property
    def registration_pending(self) -> bool:
        """Whether an unacknowledged remote registration needs recovery."""
        return False

    @property
    def requires_connection(self) -> bool:
        """Whether this client must be connected before use."""
        return self.is_stateful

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
            self._tool_list_generation += 1
            self._cached_tools = None

    def _create_http_client(
        self,
        config: HttpMCPConfig | None = None,
        headers: dict[str, str] | None = None,
    ) -> AbstractAsyncContextManager[Any]:
        """Create an HTTP MCP transport (SSE or Streamable HTTP)."""
        if config is None:
            assert isinstance(self.mcp_config, HttpMCPConfig)
            config = self.mcp_config
        if self._is_sse_url(config.url):
            return sse_client(
                url=config.url,
                headers=config.headers,
                timeout=config.timeout,
            )

        return self._create_streamable_http_client(config, headers)

    @property
    def _is_sse(self) -> bool:
        """Whether the configured URL points at the SSE transport. Only
        the path is inspected, so a query string (``/sse?key=...``) still
        resolves to SSE rather than falling through to streamable HTTP.
        """
        return self._is_sse_url(self.mcp_config.url)

    @staticmethod
    def _is_sse_url(url: str) -> bool:
        path = urlsplit(url).path
        return path.endswith("/sse") or path.endswith("/messages/")

    @asynccontextmanager
    async def _create_streamable_http_client(
        self,
        config: HttpMCPConfig,
        headers: dict[str, str] | None,
    ) -> AsyncGenerator[Any, None]:
        """Create an owned HTTP client that runtime headers can update."""
        cleanup_timeout = _cleanup_timeout(config.timeout)
        if self.is_stateful:
            client = StatefulToolHTTPClient(
                config,
                self._runtime_headers_generation,
            )
        else:
            client = create_mcp_http_client(
                headers=config.headers,
                timeout=(
                    httpx2.Timeout(config.timeout)
                    if config.timeout is not None
                    else None
                ),
            )
        # Snapshot before overlaying: clearing runtime headers restores it.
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

        static_headers = (
            self._static_headers
            if self._static_headers is not None
            else self.mcp_config.headers
        )
        previous = httpx2.Headers(static_headers)
        previous.update(self._runtime_headers)
        merged = httpx2.Headers(static_headers)
        merged.update(headers)
        # Names are normalized by Headers. Sort only by name so duplicate
        # values keep their wire order (Headers.__eq__ sorts those too).
        changed = sorted(
            previous.multi_items(),
            key=lambda item: item[0],
        ) != sorted(merged.multi_items(), key=lambda item: item[0])

        self._runtime_headers = dict(headers)
        if self._http_client is not None:
            self._http_client.headers = merged
        if changed:
            self._runtime_headers_generation += 1
            if isinstance(self._http_client, StatefulToolHTTPClient):
                self._http_client.credential_version = (
                    self._runtime_headers_generation
                )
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
            self._lifecycle_task = None
            self._close_requested = None
            self._handshake_scope = None
            self._is_connected = False
            self._cached_tools = None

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
        A failed fetch never caches a partial list.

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
        await self._discover_tools()
        if self._cached_tools is None:
            await self._discover_tools()
        if self._cached_tools is None:
            raise RuntimeError("MCP catalog changed; retry tool discovery.")
        return list(self._cached_tools)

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
        if self._cached_tools is None:
            return None
        return self.summarize_tools(self._cached_tools)

    def tool_discovery_revision(self) -> tuple[Any, ...]:
        """Identify the catalog inputs reused by one reasoning step."""
        return (
            self._tool_list_generation,
            self._runtime_headers_generation,
            self.is_connected,
            id(self._client),
            self.enabled,
            None if self.enable_tools is None else tuple(self.enable_tools),
            None if self.disable_tools is None else tuple(self.disable_tools),
        )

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
        """Share stateless discovery without sharing caller cancellation."""
        if self.is_stateful:
            return await self._fetch_tools()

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
                        # Drain late errors even if cleanup exceeds its budget.
                        cleanup = asyncio.gather(task, return_exceptions=True)
                        timeout = _cleanup_timeout(self.mcp_config.timeout)
                        try:
                            with anyio.CancelScope(shield=True):
                                await asyncio.wait((cleanup,), timeout=timeout)
                        finally:
                            # Do not wait again if the SDK defers cancellation.
                            if not task.done():
                                task.cancel()
                    elif not task.cancelled():
                        task.exception()

    async def _fetch_tools(self) -> list[mcp.types.Tool]:
        """Fetch and cache a catalog that survives the invalidation fence."""
        # Retry once if headers or a notification invalidate discovery.
        for _ in range(2):
            # Cover connection entry too: another stateless operation may
            # own the live HTTP client while this transport is initializing.
            headers_generation = self._runtime_headers_generation
            if not self.is_stateful:
                async with self._get_client_gen() as client:
                    generation = self._tool_list_generation
                    tools = await self._list_all_tools(
                        client,
                        generation,
                        headers_generation,
                    )
            else:
                self._validate_connection()
                generation = self._tool_list_generation
                tools = await self._list_all_tools(
                    self._client,
                    generation,
                    headers_generation,
                )
            if tools is not None and self._discovery_is_current(
                generation,
                headers_generation,
            ):
                self._cached_tools = tools
                return tools
        raise RuntimeError(
            f"MCP {self.name!r} tool list changed during discovery; "
            "retry the lookup.",
        )

    def _discovery_is_current(
        self,
        generation: int,
        headers_generation: int,
    ) -> bool:
        """Check that both the tool list and request headers are unchanged."""
        return (
            generation == self._tool_list_generation
            and headers_generation == self._runtime_headers_generation
        )

    async def _list_all_tools(
        self,
        client: SDKClient,
        generation: int,
        headers_generation: int,
    ) -> list[mcp.types.Tool] | None:
        """Fetch all pages in one session, or return None if invalidated."""
        res = await client.list_tools(cache_mode="refresh")
        tools = list(res.tools)
        seen: set[str] = set()
        while res.next_cursor is not None:
            # A cursor belongs to the headers and catalog that produced it.
            if not self._discovery_is_current(generation, headers_generation):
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
        return await self._list_tools(MCPClient)

    async def _list_tools(
        self,
        defaults: type["MCPClient"],
    ) -> list[ToolBase]:
        """Batch only when discovery and name lookup use the same snapshot."""
        raw_tools = await self.list_raw_tools()
        if not raw_tools:
            return []
        if (
            getattr(self.list_raw_tools, "__func__", None)
            is not defaults.list_raw_tools
            or getattr(self.get_tool, "__func__", None)
            is not defaults.get_tool
        ):
            return [await self.get_tool(tool.name) for tool in raw_tools]
        scope = self._approval_scope()
        return [self._wrap_tool(tool, scope) for tool in raw_tools]

    def _approval_scope(self) -> bytes:
        """Snapshot service configuration without retaining credential text."""
        config = json.dumps(
            (self.mcp_config.model_dump(mode="json"), self._runtime_headers),
            sort_keys=True,
        )
        return hashlib.sha256(config.encode()).digest()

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
        if self._cached_tools is None:
            await self._discover_tools()
            self._require_enabled()
        # An update can invalidate a shared discovery before its waiter runs.
        tools = self._cached_tools
        if tools is None:
            raise RuntimeError("MCP catalog changed; retry tool discovery.")
        target_tool = next(
            (tool for tool in tools if tool.name == name),
            None,
        )
        if target_tool is None:
            raise ValueError(
                f"Tool {name!r} not found in MCP server {self.name!r}",
            )

        return self._wrap_tool(target_tool, self._approval_scope())

    def _wrap_tool(self, tool: mcp.types.Tool, scope: bytes) -> MCPTool:
        """Bind a discovered descriptor to this client's connection."""
        from ..tool import MCPTool

        if not self.is_stateful:
            # Stateless: pass client generator
            return MCPTool(
                mcp_name=self.name,
                tool=tool,
                client_gen=_StatelessToolConnection(self),
                check_enabled=self._require_enabled,
                timeout=self.execution_timeout,
                stream_progress=self.stream_progress,
                trust_annotations=self.trust_annotations,
                service_scope=scope,
            )
        else:
            # Stateful: pass session
            self._validate_connection()
            return MCPTool(
                mcp_name=self.name,
                tool=tool,
                session=self._client,
                stateful_http=self._http_client
                if isinstance(self._http_client, StatefulToolHTTPClient)
                else None,
                check_enabled=self._require_enabled,
                timeout=self.execution_timeout,
                stream_progress=self.stream_progress,
                trust_annotations=self.trust_annotations,
                service_scope=scope,
            )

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
