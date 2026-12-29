# -*- coding: utf-8 -*-
"""SandboxedWorkspaceBase — shared implementation for gateway-backed
sandbox workspaces (Docker, E2B, K8s, …).

Extends :class:`WorkspaceBase` with a template-method lifecycle around
an in-sandbox MCP gateway. Subclasses only need to provide:

- :meth:`_provision_backend` — attach/create the sandbox, bind
  ``self._backend``.
- :meth:`_teardown_backend` — destroy/pause the sandbox.
- :meth:`_system_bootstrap_commands` — shell commands for builtin
  Glob/Grep dependencies (ripgrep). Independent of MCP.
- :meth:`_bootstrap_commands` — shell commands to install the gateway
  venv on first use (Docker skips this — the image already has it).
- gateway-path class attributes (see below).

Builtin Glob/Grep setup is part of every sandbox. The MCP gateway —
venv bootstrap, launch, health poll — runs only when an MCP server is
configured or first added. MCP add/remove routing, ``.mcp``
persistence, and reset live here.
"""

import asyncio
import shlex
from abc import abstractmethod

from .._logging import logger
from ..mcp import MCPClient
from ._base import WorkspaceBase
from ._gateway_client import GatewayClient
from ._utils import (
    DEFAULT_GATEWAY_LOG,
    DEFAULT_GATEWAY_SCRIPT,
    DEFAULT_GATEWAY_VENV,
    DEFAULT_GLOB_HELPER_SCRIPT,
    _read_gateway_script_bytes,
    _read_glob_helper_bytes,
)


class SandboxedWorkspaceBase(WorkspaceBase):
    """Base class for workspaces backed by an in-sandbox MCP gateway.

    Subclasses only need to set:

    - :attr:`workdir` — agent-visible root inside the sandbox.
    - :attr:`_gateway_home` — directory holding the venv, script, log.
    - :attr:`gateway_port` — TCP port the gateway listens on.

    Every other gateway path (venv, python, script, log, glob helper)
    is derived from :attr:`_gateway_home` via
    :meth:`BackendBase.join_path`.
    """

    workdir: str
    """Agent-visible root directory for workspace file operations."""

    gateway_port: int
    """TCP port the in-sandbox gateway listens on."""

    _gateway_home: str
    """Sandbox-side directory holding the gateway venv, script, log."""

    _gateway: GatewayClient | None
    """Workspace-side gateway facade. ``None`` before init / after close,
    and while no MCP server has been configured."""

    _gateway_ready: bool
    """True after the gateway process has passed its health check."""

    is_alive: bool
    """Inherited lifecycle flag, repeated for file-scoped type checks."""

    _mcp_specs: dict[tuple[str, str], list[MCPClient]]
    """Inherited MCP declarations, repeated for file-scoped type checks."""

    _bootstrap_cmd_timeout: float = 1800.0
    """Per-command timeout for system and gateway bootstrap steps.

    Subclasses lower this for lighter base images (E2B uses 600 s;
    K8s inherits the wider default for apt-get).
    """

    @property
    def _gateway_venv(self) -> str:
        """Sandbox-side path of the gateway venv root."""
        return self.get_backend().join_path(
            self._gateway_home,
            DEFAULT_GATEWAY_VENV,
        )

    @property
    def _gateway_python(self) -> str:
        """Sandbox-side path of the gateway venv python interpreter."""
        return self.get_backend().join_path(
            self._gateway_venv,
            "bin",
            "python",
        )

    @property
    def _gateway_script(self) -> str:
        """Sandbox-side path of the gateway entry script."""
        return self.get_backend().join_path(
            self._gateway_home,
            DEFAULT_GATEWAY_SCRIPT,
        )

    @property
    def _gateway_log(self) -> str:
        """Sandbox-side path of the gateway stdout/stderr log."""
        return self.get_backend().join_path(
            self._gateway_home,
            DEFAULT_GATEWAY_LOG,
        )

    @property
    def _glob_helper_path(self) -> str:
        """Standalone glob helper script used by the builtin Glob tool."""
        return self.get_backend().join_path(
            self._gateway_home,
            DEFAULT_GLOB_HELPER_SCRIPT,
        )

    def __init__(
        self,
        *,
        workspace_id: str | None = None,
        default_mcps: list[MCPClient] | None = None,
        skill_paths: list[str] | None = None,
        max_live_stateful_mcps: int | None = None,
    ) -> None:
        """Initialise sandbox-workspace state.

        Args:
            workspace_id (`str | None`, optional):
                Existing identifier; ``None`` mints a fresh UUID.
            default_mcps (`list[MCPClient] | None`, optional):
                MCPs seeded into every agent/session that has not
                declared its own.
            skill_paths (`list[str] | None`, optional):
                Local skill dirs seeded on first start.
            max_live_stateful_mcps (`int | None`, optional):
                Cap on concurrently live stateful MCP instances
                across all agents and sessions.
        """
        super().__init__(
            workspace_id=workspace_id,
            default_mcps=default_mcps,
            skill_paths=skill_paths,
            max_live_stateful_mcps=max_live_stateful_mcps,
        )
        self._gateway = None
        self._gateway_ready = False
        self._system_runtime_lock = asyncio.Lock()
        self._gateway_lock = asyncio.Lock()

    # ── subclass hooks ────────────────────────────────────────────

    @abstractmethod
    async def _provision_backend(self) -> None:
        """Provision the sandbox and bind ``self._backend``.

        Called once per :meth:`initialize`. Must leave ``self._backend``
        as a live :class:`BackendBase` ready for
        ``exec_shell`` / ``write_file`` / ``read_file``.
        """

    @abstractmethod
    async def _teardown_backend(self) -> None:
        """Destroy or pause the sandbox.

        Called once per :meth:`close`, after the gateway facade has
        been closed. Must be idempotent and swallow exceptions.
        """

    def _system_bootstrap_commands(self) -> list[str]:
        """Shell commands for builtin Glob/Grep, not the MCP gateway.

        Runs from :meth:`_ensure_system_runtime` when the Glob helper
        is missing. Subclasses whose image already ships ``ripgrep``
        and the helper (Docker) leave this empty.
        """
        return []

    def _bootstrap_commands(self) -> list[str]:
        """Shell commands that provision the gateway venv on first use.

        Runs only when :attr:`_gateway_script` is missing and an MCP
        server actually needs the gateway. Subclasses whose image
        already ships the venv (e.g. Docker) leave this empty; the
        base's fast-path skips the whole bootstrap block.
        """
        return []

    # ── lifecycle template methods ────────────────────────────────

    async def initialize(self) -> None:
        """Provision the sandbox and restore configured MCPs.

        Idempotent — a no-op when already alive. The MCP gateway is
        started here only when ``default_mcps`` or the persisted
        ``.mcp`` file is non-empty; otherwise it starts on the first
        :meth:`add_mcp`.
        """
        logger.info(
            "Initialize workspace (id=%s) from %s ...",
            self.workspace_id,
            self.__class__.__name__,
        )

        if self.is_alive:
            return

        # Set up the backend connection
        await self._provision_backend()
        assert (
            self._backend is not None
        ), "_provision_backend must set self._backend before returning"

        # Restore MCP declarations from .mcp
        self._mcp_specs = await self._restore_mcp_specs()

        # Set up the workspace layout
        await self._ensure_workspace_layout()

        # Glob/Grep do not need the MCP gateway.
        await self._ensure_system_runtime()

        # The gateway starts empty; each session registers its own
        # MCPs on its first list_mcps. Skip the install/launch/health
        # path when nothing is configured.
        if self._requires_mcp_gateway():
            await self._ensure_mcp_gateway()
        else:
            logger.info(
                "%s: skipping MCP gateway bootstrap workspace_id=%r "
                "(no default or persisted MCP servers)",
                type(self).__name__,
                self.workspace_id,
            )

        # Set up the skills if not exists
        await self._migrate_skill_layout()
        await self._setup_skills()

        self.is_alive = True

        logger.info(
            "Finished initializing workspace (id=%s) from %s.",
            self.workspace_id,
            self.__class__.__name__,
        )

    async def close(self) -> None:
        """Close the gateway facade, then tear down the sandbox.

        Idempotent — errors are swallowed so ``close`` is always
        safe to call. Safe when the gateway was never started.
        """
        self._gateway_ready = False
        self._mcp_listing_scopes.clear()
        async with self._mcp_lock, self._mcp_config_lock:
            if self._gateway is not None:
                try:
                    await self._gateway.aclose()
                except Exception:
                    pass
                self._gateway = None
            # The gateway process dies with the sandbox.
            self._mcp_instances.clear()
            self._mcp_last_used.clear()

        try:
            await self._teardown_backend()
        finally:
            self._backend = None
            self.is_alive = False

    async def reset(self) -> None:
        """Wipe workspace state; keep the sandbox and gateway alive.

        Deregisters every MCP from the gateway, clears local handles,
        and wipes ``.mcp``, ``skills/``, ``sessions/``, and ``data/``.
        ``skill_paths`` are not re-seeded, but ``default_mcps`` are:
        with ``.mcp`` gone, every agent/session is "never configured"
        again and inherits the defaults on its next ``list_mcps``.
        """
        backend = self.get_backend()
        self._mcp_listing_scopes.clear()
        async with self._mcp_lock, self._mcp_config_lock, self._skill_lock:
            await self._close_all_mcp_instances()
            self._mcp_specs.clear()
            self._mcp_catalogs.clear()
            self._equipped_partitions.clear()

            for path in (
                self._sessions_dir,
                self._data_dir,
                self._skills_dir,
                self._mcp_file,
            ):
                await backend.delete_path(path)

    # ── MCP management (gateway-routed) ───────────────────────────

    async def list_mcps(
        self,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[MCPClient]:
        """Gateway-wrapped MCP handles for one agent/session.

        Same contract as :meth:`WorkspaceBase.list_mcps`, but every
        handle is a :class:`GatewayMCPClient` proxy tagged with the two
        ids, so the gateway keeps one upstream session per agent,
        session and MCP name.

        Args:
            agent_id (`str | None`, optional):
                The owning agent. ``None`` means the legacy ``""``.
            session_id (`str | None`, optional):
                The owning session. ``None`` means the legacy ``""``.
        """
        # No gateway means no MCP is configured. Listing must not
        # install or launch one just to return an empty result.
        if self._gateway is None:
            return []
        return await super().list_mcps(
            agent_id=agent_id,
            session_id=session_id,
        )

    async def _connect_mcp(
        self,
        spec: MCPClient,
        agent_id: str,
        session_id: str,
    ) -> MCPClient:
        """Register a session-scoped proxy on the sandbox gateway."""
        if self._gateway is None:
            raise RuntimeError("Workspace has no MCP gateway attached.")
        client = self._gateway.make_client(
            spec.model_dump(mode="json"),
            agent_id=agent_id,
            session_id=session_id,
        )
        try:
            await client.connect()
        finally:
            if client.registration_pending:
                # Keep ownership even when the caller times out before ACK.
                live = self._mcp_instances.setdefault(
                    (agent_id, session_id),
                    {},
                )
                live[spec.name] = client
        return client

    async def add_mcp(
        self,
        mcp_client: MCPClient,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> MCPClient:
        """Register a new MCP server through the in-sandbox gateway.

        Args:
            mcp_client (`MCPClient`):
                The MCP to register.
            agent_id (`str | None`, optional):
                The owning agent. ``None`` means the legacy ``""``.
            session_id (`str | None`, optional):
                The owning session. ``None`` means the legacy ``""``.

        Returns:
            `MCPClient`:
                The connected gateway proxy stored by the workspace.

        Raises:
            `ValueError`:
                If the name already exists for this agent/session.
            `RuntimeError`:
                If the gateway is not attached or rejects the
                registration.
        """
        await self._ensure_mcp_gateway()
        if self._gateway is None:
            raise RuntimeError("Workspace has no MCP gateway attached.")
        agent_id, session_id = agent_id or "", session_id or ""
        async with self._mcp_lookup_lock(None, (agent_id, session_id)):
            specs = self._declared_specs(agent_id, session_id)
            if any(m.name == mcp_client.name for m in specs):
                raise ValueError(
                    f"MCP {mcp_client.name!r} already exists for "
                    f"agent={agent_id!r} session={session_id!r}.",
                )
            live = self._mcp_instances.setdefault((agent_id, session_id), {})
            previous = live.get(mcp_client.name)
            if previous is not None and previous.registration_pending:
                # An explicit add may supply different configuration on retry.
                await previous.close(ignore_errors=False)
                del live[mcp_client.name]
            client = mcp_client
            if mcp_client.enabled:
                await self._enforce_mcp_capacity(
                    agent_id,
                    session_id,
                    mcp_client,
                )
                client = await self._connect_mcp(
                    mcp_client,
                    agent_id,
                    session_id,
                )
                live[client.name] = client
            # Materialise the full list on first divergence so the
            # persisted copy is self-contained.
            await self._append_mcp_spec((agent_id, session_id), mcp_client)
            return client

    async def remove_mcp(
        self,
        name: str,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Deregister an MCP by name, closing it on the gateway.

        Gateway failures propagate without removing the local instance
        or declaration, so callers can retry the removal.

        Args:
            name (`str`):
                MCP name to remove. Unknown names log a warning and
                return silently.
            agent_id (`str | None`, optional):
                The owning agent. ``None`` means the legacy ``""``.
            session_id (`str | None`, optional):
                The owning session. ``None`` means the legacy ``""``.

        Raises:
            `RuntimeError`:
                If the gateway is not attached or rejects the removal.
            `Exception`:
                Underlying gateway request exceptions propagate unchanged,
                including backend I/O errors such as `OSError`.
        """
        agent_id, session_id = agent_id or "", session_id or ""
        if self._gateway is None:
            async with self._mcp_lock, self._mcp_config_lock:
                specs = self._declared_specs(agent_id, session_id)
                if not any(m.name == name for m in specs):
                    logger.warning(
                        "MCP %r not found for agent=%r session=%r",
                        name,
                        agent_id,
                        session_id,
                    )
                    return
            await self._ensure_mcp_gateway()
        if self._gateway is None:
            raise RuntimeError("Workspace has no MCP gateway attached.")
        async with self._mcp_lock, self._mcp_config_lock:
            specs = self._declared_specs(agent_id, session_id)
            live = self._mcp_instances.get((agent_id, session_id), {})
            instance = live.get(name)
            if instance is not None and (
                instance.is_connected or instance.registration_pending
            ):
                await instance.close(ignore_errors=False)
            live.pop(name, None)
            if not any(m.name == name for m in specs):
                if instance is None:
                    logger.warning(
                        "MCP %r not found for agent=%r session=%r",
                        name,
                        agent_id,
                        session_id,
                    )
                return
            self._mcp_catalogs.get((agent_id, session_id), {}).pop(name, None)
            self._mcp_specs[(agent_id, session_id)] = [
                m for m in specs if m.name != name
            ]
            await self._save_mcp_file()

    # ── workspace layout helpers ──────────────────────────────────

    async def _ensure_workspace_layout(self) -> None:
        """Create the standard workspace directories inside the sandbox."""
        backend = self.get_backend()
        await backend.exec_shell(
            [
                "mkdir",
                "-p",
                self.workdir,
                self._data_dir,
                self._skills_dir,
                self._sessions_dir,
                self._gateway_home,
            ],
            cwd="/",
        )

        # ``.mcp`` is not seeded: an absent file means no session
        # has diverged from default_mcps yet.

    # ── gateway lifecycle helpers ─────────────────────────────────

    def _requires_mcp_gateway(self) -> bool:
        """Whether ``initialize`` should start the MCP gateway now.

        True when :attr:`default_mcps` is non-empty or the restored
        ``.mcp`` file declares at least one server. An absent file,
        an empty object, and sessions persisted as ``[]`` do not.
        """
        if self.default_mcps:
            return True
        return any(specs for specs in self._mcp_specs.values())

    async def _run_bootstrap_commands(
        self,
        commands: list[str],
        *,
        label: str = "bootstrap",
    ) -> None:
        """Run bootstrap shell commands, raising on the first failure.

        Args:
            commands (`list[str]`):
                Shell command strings, executed in order via
                ``sh -c``.
            label (`str`, optional):
                Phrase used in the failure message. ``"bootstrap"``
                keeps the historical gateway error text.
        """
        backend = self.get_backend()
        for cmd in commands:
            result = await backend.exec_shell(
                ["sh", "-c", cmd],
                timeout=self._bootstrap_cmd_timeout,
            )
            if not result.ok():
                raise RuntimeError(
                    f"{type(self).__name__} {label} failed "
                    f"(exit {result.exit_code}) for: {cmd!r}\n"
                    f"stderr: "
                    f"{result.stderr.decode(errors='replace')}\n"
                    f"stdout: "
                    f"{result.stdout.decode(errors='replace')}",
                )

    async def _ensure_system_runtime(self) -> None:
        """Install builtin Glob/Grep dependencies without the gateway.

        Package installation runs only when the Glob helper is absent
        (fresh sandbox). A resumed sandbox or a prebuilt image that
        already has the helper does not repeat it.
        """
        async with self._system_runtime_lock:
            backend = self.get_backend()
            if await backend.file_exists(self._glob_helper_path):
                return
            logger.info(
                "%s: installing base workspace runtime workspace_id=%r",
                type(self).__name__,
                self.workspace_id,
            )
            await self._run_bootstrap_commands(
                self._system_bootstrap_commands(),
                label="system bootstrap",
            )
            await backend.write_file(
                self._glob_helper_path,
                _read_glob_helper_bytes(),
            )

    async def _ensure_mcp_gateway(self) -> None:
        """Start the gateway once, on first use.

        Concurrent callers share one bootstrap. A failed attempt does
        not stick, so a later :meth:`add_mcp` can retry. An already
        attached gateway is reused without bootstrapping again.
        """
        if self._gateway_ready or self._gateway is not None:
            return
        await self._ensure_system_runtime()
        if self._gateway_ready or self._gateway is not None:
            return
        async with self._gateway_lock:
            if self._gateway_ready or self._gateway is not None:
                return
            await self._setup_mcp_gateway()
            self._gateway_ready = True

    async def _setup_mcp_gateway(self) -> None:
        """Bootstrap a fresh gateway and verify its protocol before use."""
        backend = self.get_backend()

        # Provision the venv + script on first use. Fast-path skips
        # when the script already exists (Docker image build, E2B
        # resume, K8s PVC remount).
        gateway_script = _read_gateway_script_bytes()
        if not await backend.file_exists(self._gateway_script):
            logger.info(
                "%s: bootstrapping MCP gateway workspace_id=%r",
                type(self).__name__,
                self.workspace_id,
            )
            await self._run_bootstrap_commands(self._bootstrap_commands())
            # Glob helper first, gateway script last — a partial
            # bootstrap leaves _gateway_script absent so the next
            # initialize retries cleanly.
            if self._glob_helper_path is not None:
                await backend.write_file(
                    self._glob_helper_path,
                    _read_glob_helper_bytes(),
                )
            await backend.write_file(self._gateway_script, gateway_script)
        elif await backend.read_file(self._gateway_script) != gateway_script:
            # Resumed sandboxes and prebuilt images may still have a gateway
            # that cannot reconcile interrupted registrations.
            await backend.write_file_atomic(
                self._gateway_script,
                gateway_script,
            )

        # Clear any gateway left running by a previous resume so the
        # new one can bind the port cleanly. Keep this in a separate
        # shell command from launch: some providers expose the full
        # launch shell command line to ``pkill -f``, which would also
        # contain the gateway script path and terminate the launch
        # before ``nohup`` starts.
        await backend.exec_shell(
            ["sh", "-c", "pkill -f '[_]mcp_gateway_app.py' || true"],
        )

        # Launch. The gateway starts with an empty registry — it never
        # reads ``.mcp``; every MCP is registered through it on demand.
        launch_cmd = (
            f"nohup {shlex.quote(self._gateway_python)} -I -u "
            f"{shlex.quote(self._gateway_script)} "
            f"--port {self.gateway_port} "
            f"> {shlex.quote(self._gateway_log)} 2>&1 &"
        )
        await backend.exec_shell(["sh", "-c", launch_cmd])

        # Wait for ``/health``; on timeout, tail the gateway log.
        gateway = GatewayClient(
            backend=backend,
            gateway_port=self.gateway_port,
            timeout=30.0,
            gateway_log_path=self._gateway_log,
        )
        health_timeout = 30.0
        deadline = asyncio.get_event_loop().time() + health_timeout
        delay = 0.1
        while asyncio.get_event_loop().time() < deadline:
            if await gateway.health(require_compatible=True):
                self._gateway = gateway
                break
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 1.0)
        else:
            # Leave the gateway unset so a later add_mcp can retry.
            self._gateway = None
            try:
                log = await backend.read_file(self._gateway_log)
                tail = log[-2000:].decode(errors="replace")
            except Exception:
                tail = "<no gateway log available>"
            raise RuntimeError(
                f"gateway did not report the required protocol within "
                f"{health_timeout}s. "
                f"Tail of {self._gateway_log}:\n{tail}",
            )

        # Nothing is registered here — sessions register on demand.
