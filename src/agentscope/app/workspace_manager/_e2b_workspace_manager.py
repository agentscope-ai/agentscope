# -*- coding: utf-8 -*-
"""E2BWorkspaceManager — lifecycle manager for :class:`E2BWorkspace`.

Mirrors :class:`DockerWorkspaceManager` 1:1 in its public surface
(``get_workspace`` / ``create_workspace`` / ``close`` / ``close_all``)
so callers — notably :class:`agentscope.app._service.ChatService` —
do not branch on backend.

Differences from the Docker manager:

* No ``basedir`` / ``_workdir_for`` — E2B sandboxes carry their own
  filesystem state across pause/resume, so there is nothing to
  bind-mount and nothing to lay out on the host.
* No image build parameters (``base_image`` / ``node_version``); E2B
  attaches to a pre-built template plus a runtime bootstrap.
* Reattachment uses E2B sandbox metadata. The ``workspace_id`` is
  written into the sandbox's metadata at create time and looked up via
  ``AsyncSandbox.list(query=...)`` inside
  :meth:`E2BWorkspace.initialize`. The manager itself is metadata-blind
  — it just forwards ``workspace_id`` and lets the workspace handle the
  reattach.
* ``user_id`` / ``agent_id`` are surfaced as extra sandbox metadata
  (``agentscope.user.id`` / ``agentscope.agent.id``) so users can
  filter their own sandboxes in the E2B dashboard. They do **not**
  participate in cache key resolution; the cache is keyed strictly on
  ``workspace_id`` (same as Docker).
* Idle workspaces are evicted by a dedicated background sweeper task
  started in :meth:`__aenter__` and cancelled in :meth:`__aexit__` —
  not lazily on each :meth:`get_workspace` call.
* ``close_all`` fans calls out with :func:`asyncio.gather` because
  ``sandbox.pause()`` is a remote round-trip per sandbox; sequentialising
  it on app shutdown produces a noticeable stall.
"""

import asyncio
import time
from typing import Self, cast
from weakref import WeakValueDictionary

from typing_extensions import deprecated

from ..._logging import logger
from ...mcp import MCPClient
from ...workspace import E2BWorkspace
from ...workspace._lease import validate_renew_interval
from ...workspace._e2b._constants import (
    DEFAULT_GATEWAY_PORT,
    DEFAULT_TEMPLATE,
    DEFAULT_TIMEOUT,
)
from ._base import WorkspaceManagerBase, IsolationPolicy
from ._prewarm import PrewarmConfig, WorkspacePrewarmMixin

DEFAULT_SWEEP_INTERVAL = 300.0


class E2BWorkspaceManager(
    WorkspacePrewarmMixin[E2BWorkspace],
    WorkspaceManagerBase,
):
    """Manages :class:`E2BWorkspace` instances with TTL-based caching.

    Use the manager as an ``async with`` context manager: entering it
    starts the TTL sweeper task, exiting it stops the sweeper and then
    closes every cached workspace via :meth:`close_all`.
    """

    def __init__(
        self,
        *,
        isolation: IsolationPolicy = IsolationPolicy.PER_AGENT,
        template: str = DEFAULT_TEMPLATE,
        api_key: str = "",
        domain: str = "",
        timeout_seconds: int = DEFAULT_TIMEOUT,
        renew_interval_seconds: float | None = None,
        gateway_port: int = DEFAULT_GATEWAY_PORT,
        env: dict[str, str] | None = None,
        sandbox_metadata: dict[str, str] | None = None,
        extra_pip: list[str] | None = None,
        default_mcps: list[MCPClient] | None = None,
        skill_paths: list[str] | None = None,
        ttl: float = 3600.0,
        sweep_interval: float = DEFAULT_SWEEP_INTERVAL,
        prewarm: PrewarmConfig | None = None,
    ) -> None:
        """Initialize the E2B workspace manager.

        Args:
            isolation (`IsolationPolicy`, defaults to `PER_AGENT`):
                Isolation grain for :meth:`assign_workspace_id`. See
                :class:`DockerWorkspaceManager` for semantics.
            template (`str`, defaults to `DEFAULT_TEMPLATE`):
                E2B template id passed to every workspace this
                manager produces. Defaults to ``"base"``.
            api_key (`str`, defaults to `""`):
                E2B API key. ``""`` falls back to the ``E2B_API_KEY``
                env var on the SDK side.
            domain (`str`, defaults to `""`):
                Optional custom E2B domain (self-hosted etc.).
            timeout_seconds (`int`, defaults to `DEFAULT_TIMEOUT`):
                Sandbox keep-alive timeout passed to
                ``AsyncSandbox.create`` / ``AsyncSandbox.connect``.
                Commands renew while running. Allow for idle gaps.
            renew_interval_seconds (`float | None`, optional):
                Seconds between renewals. Defaults to half the lease.
                Zero renews on every access.
            gateway_port (`int`, defaults to `DEFAULT_GATEWAY_PORT`):
                TCP port the in-sandbox gateway listens on.
            env (`dict[str, str] | None`, optional):
                Environment variables baked into the sandbox at
                create time.
            sandbox_metadata (`dict[str, str] | None`, optional):
                Extra metadata merged with the per-workspace
                ``agentscope.workspace.id`` / ``agentscope.user.id`` /
                ``agentscope.agent.id`` keys. Useful for downstream
                E2B dashboard filtering.
            extra_pip (`list[str] | None`, optional):
                Extra Python packages to install into the gateway
                venv during bootstrap.
            default_mcps (`list[MCPClient] | None`, optional):
                MCP clients seeded into brand-new workspaces. Ignored
                on subsequent reattachments — the sandbox's persisted
                ``.mcp`` file wins.
            skill_paths (`list[str] | None`, optional):
                Skill directories seeded into brand-new workspaces.
            ttl (`float`, defaults to `3600.0`):
                Seconds before an idle cached workspace is evicted
                and its sandbox paused.
            sweep_interval (`float`, defaults to `DEFAULT_SWEEP_INTERVAL`):
                How often (seconds) the background sweeper wakes up
                to look for idle workspaces. Defaults to 5 minutes.
            prewarm (`PrewarmConfig | None`, optional):
                Keep this many sandboxes created and idle, ready to be
                handed to the next session that needs one. ``None``
                disables pre-warming. Idle sandboxes stay running, so
                they bill while they wait — keep the buffer small.
        """
        self._template = template
        self._api_key = api_key
        self._domain = domain
        validate_renew_interval(timeout_seconds, renew_interval_seconds)
        self._renew_interval_seconds = renew_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._gateway_port = gateway_port
        self._env = dict(env or {})
        self._sandbox_metadata = dict(sandbox_metadata or {})
        self._extra_pip = list(extra_pip or [])
        self._default_mcps = list(default_mcps or [])
        self._skill_paths = list(skill_paths or [])
        self._ttl = ttl
        self._sweep_interval = sweep_interval
        WorkspacePrewarmMixin.__init__(self, prewarm=prewarm)
        WorkspaceManagerBase.__init__(self, isolation=isolation)

        # workspace_id → (workspace, last_access_monotonic)
        self._cache: dict[str, tuple[E2BWorkspace, float]] = {}
        # Weak references release idle workspace locks.
        self._workspace_locks: WeakValueDictionary[
            str,
            asyncio.Lock,
        ] = WeakValueDictionary()
        self._lock = asyncio.Lock()
        self._sweep_task: asyncio.Task | None = None

    async def _get_workspace_lock(self, workspace_id: str) -> asyncio.Lock:
        """Look up the workspace lock under the manager lock."""
        async with self._lock:
            workspace_lock = self._workspace_locks.get(workspace_id)
            if workspace_lock is None:
                workspace_lock = asyncio.Lock()
                self._workspace_locks[workspace_id] = workspace_lock
            return workspace_lock

    # ── metadata helper ───────────────────────────────────────────

    def _metadata_for(
        self,
        user_id: str,
        agent_id: str,
    ) -> dict[str, str]:
        """Build the extra sandbox metadata for ``(user_id, agent_id)``.

        ``E2BWorkspace`` always sets ``agentscope.workspace.id`` itself;
        we add the user/agent keys here so they show up alongside it
        in the E2B dashboard's metadata filter UI.
        """
        return {
            "agentscope.user.id": user_id,
            "agentscope.agent.id": agent_id,
            **self._sandbox_metadata,
        }

    # ── workspace construction ────────────────────────────────────

    async def _build_and_start(
        self,
        *,
        workspace_id: str | None,
        user_id: str,
        agent_id: str,
    ) -> E2BWorkspace:
        """Construct an :class:`E2BWorkspace` and run its full ``initialize``.

        ``workspace_id=None`` lets :class:`WorkspaceBase` allocate a
        fresh UUID — used by :meth:`create_workspace`. Otherwise the
        provided id is forwarded so reattachment by metadata works on
        the second call.
        """
        ws = E2BWorkspace(
            workspace_id=workspace_id,
            template=self._template,
            api_key=self._api_key,
            domain=self._domain,
            timeout_seconds=self._timeout_seconds,
            renew_interval_seconds=self._renew_interval_seconds,
            gateway_port=self._gateway_port,
            env=self._env,
            sandbox_metadata=self._metadata_for(user_id, agent_id),
            extra_pip=self._extra_pip,
            default_mcps=self._default_mcps,
            skill_paths=self._skill_paths,
        )
        try:
            await ws.initialize()
        except BaseException:
            # The remote sandbox may already exist — initialize also
            # bootstraps the gateway, and that half can fail on its
            # own. Nothing else holds this workspace, so it would bill
            # forever.
            await self._dispose_prewarmed(ws)
            raise
        return ws

    # ── pre-warming hooks ─────────────────────────────────────────

    async def _create_prewarmed(self) -> E2BWorkspace:
        """Create a sandbox for nobody in particular.

        Carries no ``(user, agent)`` metadata — it is stamped with the
        workspace id only, which is all reattachment needs.
        """
        ws = await self._build_and_start(
            workspace_id=None,
            user_id="",
            agent_id="",
        )
        logger.info(
            "E2BWorkspaceManager: pre-warmed workspace %s",
            ws.workspace_id,
        )
        return ws

    async def _adopt_prewarmed(self, workspace: E2BWorkspace) -> None:
        """Track a handed-out sandbox under the ordinary TTL cache."""
        key = workspace.workspace_id
        lock = await self._get_workspace_lock(key)
        async with lock:
            async with self._lock:
                self._cache[key] = (workspace, time.monotonic())

    async def _dispose_prewarmed(self, workspace: E2BWorkspace) -> None:
        """Kill a sandbox nobody will come looking for.

        ``close`` only pauses, so that the next ``initialize`` can
        reattach by metadata. An unclaimed sandbox has no such future:
        its id was never persisted, nothing will look it up, and a
        paused sandbox bills for its snapshot indefinitely.
        """
        sandbox = workspace._sandbox  # pylint: disable=protected-access
        if sandbox is not None:
            try:
                await sandbox.kill()
                # pylint: disable-next=protected-access
                workspace._sandbox = None
            except Exception as e:
                logger.warning(
                    "E2BWorkspaceManager: failed to kill unclaimed "
                    "sandbox %s: %s",
                    workspace.workspace_id,
                    e,
                )
        await workspace.close()

    # ── public API ────────────────────────────────────────────────

    async def get_workspace(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        workspace_id: str | None = None,
    ) -> E2BWorkspace:
        """Return an initialised workspace, reattaching on cache miss.

        On miss the manager calls ``E2BWorkspace(workspace_id=…)`` and
        relies on its ``initialize`` to find any existing sandbox via
        ``AsyncSandbox.list(query=SandboxQuery(metadata=...))`` and
        ``connect`` to it (auto-resuming if paused) — or to ``create``
        a fresh sandbox otherwise.

        Cached workspaces renew their lease when due. A confirmed missing
        sandbox is replaced under the same workspace ID. Files from the
        expired sandbox may be lost.

        Eviction of idle workspaces is *not* performed here — the
        background sweeper started by :meth:`__aenter__` handles that.

        Args:
            user_id (`str`):
                Owning user identifier (forwarded as sandbox metadata
                only — not part of the cache key).
            agent_id (`str`):
                Agent identifier (forwarded as sandbox metadata only
                — not part of the cache key).
            session_id (`str`):
                Session identifier (unused; sandboxes are
                per-workspace, sessions partition under
                ``sessions/<session_id>/``).
            workspace_id (`str | None`, optional):
                Stable workspace identifier — the cache key and the
                value stored in the sandbox's
                ``agentscope.workspace.id`` metadata. When unset
                the manager falls back to
                :meth:`assign_workspace_id`.

        Returns:
            `E2BWorkspace`:
                A live, initialised workspace.
        """
        del session_id  # accepted for interface parity; not used here

        if not workspace_id:
            workspace_id = await self.assign_workspace_id(
                user_id=user_id,
                agent_id=agent_id,
                session_id="",
            )

        workspace_id = cast(str, workspace_id)
        # Keep remote calls outside the manager-wide lock.
        workspace_lock = await self._get_workspace_lock(workspace_id)
        async with workspace_lock:
            async with self._lock:
                cached = self._cache.get(workspace_id)
            if cached is not None:
                ws, _ = cached
                reusable = await ws.prepare_for_reuse()
                async with self._lock:
                    if reusable and not ws.lease_lost:
                        self._cache[workspace_id] = (ws, time.monotonic())
                        return ws
                    self._cache.pop(workspace_id, None)
                logger.warning(
                    "E2B workspace %r lost sandbox %r; recreating "
                    "it. Ephemeral workspace data may have been lost.",
                    workspace_id,
                    ws.sandbox_id,
                )
                await self._safe_close(ws)

            ws = await self._build_and_start(
                workspace_id=workspace_id,
                user_id=user_id,
                agent_id=agent_id,
            )
            async with self._lock:
                self._cache[workspace_id] = (ws, time.monotonic())
            return ws

    @deprecated(
        "E2BWorkspaceManager.create_workspace is deprecated; "
        "use get_workspace(workspace_id=None) instead.",
        category=None,
    )
    async def create_workspace(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> E2BWorkspace:
        """Build a brand-new workspace and track it.

        .. deprecated::
            Use :meth:`get_workspace` with ``workspace_id=None`` — it
            falls back to :meth:`assign_workspace_id` under the
            manager's isolation policy and reuses the cache path.

        Args:
            user_id (`str`):
                Owning user identifier (forwarded as sandbox metadata).
            agent_id (`str`):
                Agent identifier (forwarded as sandbox metadata).
            session_id (`str`):
                Session identifier (accepted for parity; not used
                here).

        Returns:
            `E2BWorkspace`:
                The newly built workspace, already initialised.
        """
        del session_id  # accepted for interface parity; not used here

        ws = await self._build_and_start(
            workspace_id=None,
            user_id=user_id,
            agent_id=agent_id,
        )
        await self._adopt_prewarmed(ws)
        return ws

    async def close(self, workspace_id: str) -> None:
        """Close (= pause the sandbox) and evict a single workspace."""
        workspace_lock = await self._get_workspace_lock(workspace_id)
        async with workspace_lock:
            async with self._lock:
                entry = self._cache.pop(workspace_id, None)
            if entry is None:
                return
            ws, _ = entry
            await self._safe_close(ws)

    async def close_all(self) -> None:
        """Close every cached workspace in parallel.

        ``sandbox.pause()`` is a remote round-trip per sandbox; doing
        it sequentially on shutdown would produce unnecessary latency.
        Include workspaces with in-flight operations.
        """
        async with self._lock:
            workspace_ids = list(
                dict.fromkeys(
                    list(self._cache) + list(self._workspace_locks),
                ),
            )
        if not workspace_ids:
            return
        await asyncio.gather(
            *(self.close(workspace_id) for workspace_id in workspace_ids),
            return_exceptions=True,
        )

    # ── async context manager ─────────────────────────────────────

    async def __aenter__(self) -> Self:
        """Start the TTL sweeper task and fill the pre-warm buffer."""
        if self._sweep_task is None:
            self._sweep_task = asyncio.create_task(self._sweep_loop())
        self._start_prewarm()
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Stop the sweeper and buffer, then close every workspace."""
        await self._stop_prewarm()
        if self._sweep_task is not None:
            self._sweep_task.cancel()
            try:
                await self._sweep_task
            except (asyncio.CancelledError, Exception):
                pass
            self._sweep_task = None
        await self.close_all()

    # ── background sweeper ───────────────────────────────────────

    async def _sweep_loop(self) -> None:
        """Periodically pause idle workspaces.

        Runs forever until cancelled. Each tick pops every cache entry
        whose last-access is older than ``ttl`` and closes it outside
        the lock; exceptions during close are logged and swallowed so
        one bad sandbox does not poison the sweeper.
        """
        while True:
            try:
                await asyncio.sleep(self._sweep_interval)
            except asyncio.CancelledError:
                return
            try:
                await self._sweep_once()
            except Exception:
                logger.exception("E2B workspace sweeper tick failed")

    async def _sweep_once(self) -> None:
        """One sweeper tick: evict expired entries and close them."""
        cutoff = time.monotonic() - self._ttl
        async with self._lock:
            expired_ids = [
                wid for wid, (_, ts) in self._cache.items() if ts < cutoff
            ]
        if not expired_ids:
            return
        await asyncio.gather(
            *(
                self._close_if_expired(workspace_id, cutoff)
                for workspace_id in expired_ids
            ),
            return_exceptions=True,
        )

    async def _close_if_expired(
        self,
        workspace_id: str,
        cutoff: float,
    ) -> None:
        """Recheck the idle cutoff under the workspace lock before closing."""
        workspace_lock = await self._get_workspace_lock(workspace_id)
        async with workspace_lock:
            async with self._lock:
                entry = self._cache.get(workspace_id)
                if entry is None or entry[1] >= cutoff:
                    return
                ws, _ = self._cache.pop(workspace_id)
            await self._safe_close(ws)

    @staticmethod
    async def _safe_close(ws: E2BWorkspace) -> None:
        """Close a workspace, logging any failure instead of raising."""
        try:
            await ws.close()
        except Exception:
            logger.exception(
                "Failed to close E2BWorkspace %s",
                ws.workspace_id,
            )
