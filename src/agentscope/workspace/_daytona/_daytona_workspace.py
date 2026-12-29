# -*- coding: utf-8 -*-
"""DaytonaWorkspace — sandboxed workspace backed by Daytona.

Architecture
------------

Mirrors :class:`agentscope.workspace.E2BWorkspace` and
:class:`agentscope.workspace.DockerWorkspace` at the AgentScope
boundary, but swaps the provider runtime for the Daytona SDK:

* **Lifecycle.** ``initialize()`` is inherited from
  :class:`SandboxedWorkspaceBase`; it calls
  :meth:`_provision_backend` to look up a sandbox by the
  ``agentscope.workspace.id`` label, start / recover an existing
  candidate when possible, or create a new sandbox and run bootstrap.
  ``close()`` calls :meth:`_teardown_backend`, which uses Daytona
  ``stop(force=False)`` so filesystem persistence survives reattach.
* **Persistence.** Sandbox filesystem state is the persistence layer.
  ``.mcp``, ``skills/``, ``sessions/`` and ``data/`` are managed by
  :class:`WorkspaceBase` under the SDK-reported workdir.
* **Bootstrap.** First-time provisioning installs ripgrep, uv, the
  gateway virtualenv, AgentScope itself, the gateway script and the
  glob helper. Bootstrap is detected by probing the gateway script path
  inside the sandbox and is safe to rerun when a previous attempt was
  interrupted.
* **MCP gateway.** Identical to Docker/E2B after the shared-base
  migration: a FastAPI process runs inside the sandbox. Host-side calls
  drive the gateway through :class:`GatewayClient`, which runs an
  in-sandbox ``python3 -c`` shim via :meth:`DaytonaBackend.exec_shell`.
  Daytona preview URLs are not part of the internal gateway path.
* **SDK paths.** The real workdir and user home are read from Daytona
  before deriving gateway paths. The implementation does not assume a
  fixed OS user, root home, or ``/home/daytona`` layout.
* **Service-layer index.** The host stores only ``workspace_id``; the
  sandbox carries ``METADATA_WORKSPACE_ID_KEY = workspace_id`` in its
  Daytona labels. Manager code asks the workspace to reattach by that
  label on cache miss.

Configuration is per-workspace. The manager handles cache and TTL
eviction; each workspace owns its own ``AsyncDaytona`` client and
runtime sandbox handle.
"""

from __future__ import annotations

import asyncio
import posixpath
import shlex
from typing import Any

from ..._logging import logger
from ...mcp import MCPClient
from .._sandboxed_base import SandboxedWorkspaceBase
from .._utils import (
    UV_VERSION,
    _GATEWAY_BASE_REQUIREMENTS,
    DEFAULT_WORKSPACE_INSTRUCTIONS,
)
from ._constants import (
    DEFAULT_GATEWAY_PORT,
    DEFAULT_TIMEOUT,
    GATEWAY_HOME_NAME,
    METADATA_WORKSPACE_ID_KEY,
)
from ._daytona_backend import DaytonaBackend

# ── the workspace ──────────────────────────────────────────────────


class DaytonaWorkspace(SandboxedWorkspaceBase):
    """Workspace backed by a Daytona sandbox.

    ``default_mcps`` and ``skill_paths`` are seed-time inputs and are
    not interpreted until :meth:`initialize`, after the Daytona backend
    has been provisioned and the shared sandbox lifecycle can restore
    persisted state.
    """

    # Gateway home is derived from Daytona SDK path APIs during
    # ``_provision_backend``; the shared base derives venv, python,
    # script, log and glob-helper paths from this anchor.
    _gateway_home: str

    def __init__(
        self,
        *,
        workspace_id: str | None = None,
        api_key: str = "",
        api_url: str = "",
        target: str = "",
        timeout_seconds: int = DEFAULT_TIMEOUT,
        gateway_port: int = DEFAULT_GATEWAY_PORT,
        env: dict[str, str] | None = None,
        sandbox_metadata: dict[str, str] | None = None,
        extra_pip: list[str] | None = None,
        instructions: str = DEFAULT_WORKSPACE_INSTRUCTIONS,
        default_mcps: list[MCPClient] | None = None,
        skill_paths: list[str] | None = None,
        os_user: str | None = None,
        auto_stop_interval: int | None = None,
    ) -> None:
        """Construct a :class:`DaytonaWorkspace`.

        The sandbox is *not* started here — call :meth:`initialize`
        (or use the workspace as an ``async`` context manager).

        Args:
            workspace_id (`str | None`, optional):
                Stable identifier; also stored in Daytona labels for
                reattachment. ``None`` generates a fresh UUID.
            api_key (`str`, defaults to `""`):
                Daytona API key. ``""`` lets the SDK read credentials
                from its normal environment.
            api_url (`str`, defaults to `""`):
                Optional Daytona API URL for self-hosted deployments.
                Empty string defers to SDK defaults.
            target (`str`, defaults to `""`):
                Optional Daytona target / region. Empty string defers
                to SDK defaults.
            timeout_seconds (`int`, defaults to `DEFAULT_TIMEOUT`):
                Timeout for create, start, recover, stop, waiting for a pause,
                and applying the auto-stop interval on reattachment.
            gateway_port (`int`, defaults to `DEFAULT_GATEWAY_PORT`):
                TCP port the in-sandbox gateway listens on.
            env (`dict[str, str] | None`, optional):
                Environment variables passed to Daytona create params
                as ``env_vars``.
            sandbox_metadata (`dict[str, str] | None`, optional):
                Extra labels merged with the workspace-id label. Useful
                for dashboard filtering by user / agent.
            extra_pip (`list[str] | None`, optional):
                Extra Python packages installed into the gateway venv
                during bootstrap.
            instructions (`str`, defaults to `DEFAULT_WORKSPACE_INSTRUCTIONS`):
                System-prompt fragment template (supports ``{workdir}``).
            default_mcps (`list[MCPClient] | None`, optional):
                MCPs registered on first init when no persisted
                ``.mcp`` exists.
            skill_paths (`list[str] | None`, optional):
                Local skill dirs seeded into ``skills/`` on first init.
            os_user (`str | None`, optional):
                Optional Daytona OS user. ``None`` means AgentScope
                lets Daytona and the selected snapshot decide.
            auto_stop_interval (`int | None`, optional):
                Minutes of inactivity before Daytona automatically stops
                the sandbox. ``None`` preserves the provider's policy;
                ``0`` disables auto-stop and a positive integer sets the
                interval. Applies to newly created and reattached
                sandboxes. Initialization fails if the requested policy
                cannot be applied. For long-running tasks, set this to
                ``0`` to disable provider auto-stop.

        Raises:
            TypeError:
                If ``auto_stop_interval`` is not ``None`` or an integer
                (booleans are not accepted).
            ValueError:
                If ``auto_stop_interval`` is negative.
        """
        _validate_auto_stop_interval(auto_stop_interval)
        super().__init__(
            workspace_id=workspace_id,
            default_mcps=default_mcps,
            skill_paths=skill_paths,
        )

        # ── serializable config ─────────────────────────────────
        self.workdir = ""
        self.api_key = api_key
        self.api_url = api_url
        self.target = target
        self.timeout_seconds = timeout_seconds
        self.gateway_port = gateway_port
        self.env: dict[str, str] = dict(env or {})
        self.sandbox_metadata: dict[str, str] = dict(sandbox_metadata or {})
        self.extra_pip: list[str] = list(extra_pip or [])
        self.instructions = instructions
        self.os_user = os_user
        self.auto_stop_interval = auto_stop_interval

        # ── SDK-derived paths ───────────────────────────────────
        self._user_home: str
        self._uv_bin: str

        # ── runtime state (Daytona-only) ────────────────────────
        self._daytona: Any = None
        self._sandbox: Any = None
        self._sandbox_created = False
        self._backend: DaytonaBackend | None = None

    # ── lifecycle hooks ─────────────────────────────────────────

    @property
    def sandbox_id(self) -> str | None:
        """Daytona sandbox id, or ``None`` if not started."""
        return self._sandbox.id if self._sandbox is not None else None

    async def _provision_backend(self) -> None:
        """Reattach or create the sandbox and bind the backend.

        First-time provisioning also runs bootstrap (tools → uv →
        gateway venv → agentscope → helper scripts). Bootstrap is
        detected by the gateway script path derived from the Daytona SDK
        and every step is idempotent so an interrupted bootstrap
        re-runs cleanly. The workspace layout (``workdir`` /
        ``_gateway_home`` / data / skills / sessions) is created by
        :meth:`SandboxedWorkspaceBase._ensure_workspace_layout` right
        after this hook, so it is not created here.
        """
        await self._attach_or_create_sandbox()
        await self._derive_sdk_paths()
        self._backend = DaytonaBackend(self._sandbox, workdir=self.workdir)

    async def _teardown_backend(self) -> None:
        """Gracefully stop the sandbox and release the SDK client.

        ``sandbox.stop(force=False)`` — not force stop / archive — so
        the next :meth:`initialize` can reattach via labels and reuse
        the persistent filesystem. A sandbox created by an initialization
        that then failed is the exception: nothing was ever handed out
        from it, so it is deleted instead of parked, and the next start
        builds a clean one. Errors are swallowed.
        """
        if self._sandbox is not None:
            if (
                self._init_failed
                and self._sandbox_created
                and self._daytona is not None
            ):
                try:
                    await self._daytona.delete(self._sandbox)
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "DaytonaWorkspace: delete of an unclaimed sandbox "
                        "failed: %s",
                        e,
                    )
            else:
                try:
                    await self._sandbox.stop(
                        timeout=self.timeout_seconds,
                        force=False,
                    )
                except Exception as e:  # noqa: BLE001
                    logger.warning("DaytonaWorkspace: stop failed: %s", e)
            self._sandbox = None

        if self._daytona is not None:
            try:
                await self._daytona.close()
            except Exception as e:  # noqa: BLE001
                logger.warning("DaytonaWorkspace: client close failed: %s", e)
            self._daytona = None

    # ── instructions ────────────────────────────────────────────

    async def get_instructions(self) -> str:
        """Return the system-prompt fragment for this workspace.

        Substitutes ``{workdir}`` in the configured template with the
        SDK-reported sandbox workdir. Before initialization, a readable
        placeholder is used because Daytona paths are not known yet.
        """
        return self.instructions.format(
            backend="Daytona-based",
            workdir=self.workdir or "<unknown>",
        )

    # ── internals: Daytona client / sandbox attach / create ─────

    async def _get_daytona_client(self) -> Any:
        """Return a per-workspace ``AsyncDaytona`` client.

        Daytona SDK clients own network resources, so the workspace
        does not share a global client with the manager or with other
        workspaces. Empty config fields are omitted so the SDK can read
        its normal environment defaults.
        """
        if self._daytona is not None:
            return self._daytona

        from daytona import AsyncDaytona, DaytonaConfig

        config_kwargs: dict[str, str] = {}
        if self.api_key:
            config_kwargs["api_key"] = self.api_key
        if self.api_url:
            config_kwargs["api_url"] = self.api_url
        if self.target:
            config_kwargs["target"] = self.target

        if config_kwargs:
            self._daytona = AsyncDaytona(DaytonaConfig(**config_kwargs))
        else:
            self._daytona = AsyncDaytona()
        return self._daytona

    async def _attach_or_create_sandbox(self) -> None:
        """Reattach to an existing sandbox by label, or create one.

        Try matching candidates in order of provider timestamp, newest
        first. Track the current candidate during readiness and policy
        updates so the manager can stop it if initialization fails.
        Skip confirmed deletions and create a sandbox if none remain.
        """
        # Only resources created by this attempt may be deleted on failure.
        self._sandbox_created = False
        candidates = await self._find_existing_sandboxes()
        client = await self._get_daytona_client()

        for candidate in candidates:
            self._sandbox = candidate
            if await self._ensure_existing_sandbox_ready(candidate):
                if self.auto_stop_interval is not None:
                    await self._apply_auto_stop(candidate)
                return
            self._sandbox = None

        self._sandbox = await client.create(
            self._create_params(),
            timeout=self.timeout_seconds,
        )
        self._sandbox_created = True

    async def _apply_auto_stop(self, sandbox: Any) -> None:
        """Apply an explicit policy within the workspace timeout."""
        try:
            async with asyncio.timeout(self.timeout_seconds or None):
                await sandbox.set_autostop_interval(self.auto_stop_interval)
        except Exception as exc:
            exc.add_note(
                f"Applying auto_stop_interval={self.auto_stop_interval} "
                f"to Daytona sandbox {sandbox.id!r} during reattachment.",
            )
            raise

    async def _find_existing_sandboxes(self) -> list[Any]:
        """List usable Daytona sandboxes for this workspace, newest first.

        Daytona may return started, stopped, paused, transitional, or
        error-state sandboxes. Candidate filtering is intentionally
        conservative: unrecoverable errors are ignored, while stopped,
        paused and pausing sandboxes can be resumed again.

        Returns:
            Matching sandbox objects ordered by provider timestamp.
        """
        from daytona import ListSandboxesQuery, SandboxState

        client = await self._get_daytona_client()
        query = ListSandboxesQuery(
            labels={METADATA_WORKSPACE_ID_KEY: self.workspace_id},
            states=[
                SandboxState.STARTED,
                SandboxState.STOPPED,
                SandboxState.STARTING,
                SandboxState.STOPPING,
                SandboxState.ERROR,
                SandboxState.PAUSING,
                SandboxState.PAUSED,
                SandboxState.RESUMING,
            ],
        )

        usable = [
            sandbox
            async for sandbox in client.list(query)
            if self._is_candidate_usable(sandbox)
        ]
        if len(usable) > 1:
            logger.warning(
                "DaytonaWorkspace: %d sandboxes match workspace_id=%r; "
                "will try newest first",
                len(usable),
                self.workspace_id,
            )
        usable.sort(key=_candidate_sort_key, reverse=True)
        return usable

    def _is_candidate_usable(self, sandbox: Any) -> bool:
        """Return whether a listed sandbox can be attached.

        Recoverable error sandboxes can be recovered; unrecoverable
        error sandboxes are ignored so a fresh sandbox can be created.
        """
        state = _state_value(sandbox.state)
        if state == "error":
            return bool(sandbox.recoverable)
        return state in {
            "started",
            "stopped",
            "starting",
            "stopping",
            "pausing",
            "paused",
            "resuming",
        }

    async def _ensure_existing_sandbox_ready(self, sandbox: Any) -> bool:
        """Start or recover the candidate, returning False if it was deleted.

        Daytona exposes different state transitions for stopped,
        paused, pausing, stopping, starting, resuming and recoverable error
        sandboxes. This method normalizes those states into a running
        sandbox before bootstrap / gateway setup continues.
        """
        from daytona import DaytonaNotFoundError

        state = _state_value(sandbox.state)
        if state == "pausing":
            state = await self._wait_for_pause(sandbox)
            if state == "destroyed":
                return False
            if not self._is_candidate_usable(sandbox):
                raise RuntimeError(
                    f"Cannot reattach Daytona sandbox in state {state!r}.",
                )

        if state == "error":
            await sandbox.recover(timeout=self.timeout_seconds)
        elif state in {"stopped", "paused"}:
            await sandbox.start(timeout=self.timeout_seconds)
        elif state == "stopping":
            await sandbox.wait_for_sandbox_stop(
                timeout=self.timeout_seconds,
            )
            if _state_value(sandbox.state) == "destroyed":
                return False
            await sandbox.start(timeout=self.timeout_seconds)
        elif state in {"starting", "resuming"}:
            await sandbox.wait_for_sandbox_start(
                timeout=self.timeout_seconds,
            )

        try:
            await sandbox.refresh_data()
        except DaytonaNotFoundError:
            return False
        return _state_value(sandbox.state) != "destroyed"

    async def _wait_for_pause(self, sandbox: Any) -> str:
        """Poll until pausing finishes or the workspace timeout expires."""
        from daytona import DaytonaError, DaytonaNotFoundError

        delay = 0.2
        async with asyncio.timeout(self.timeout_seconds or None):
            while True:
                try:
                    await sandbox.refresh_data()
                except DaytonaNotFoundError:
                    return "destroyed"
                except DaytonaError as exc:
                    if exc.status_code not in (429, 502, 503, 504):
                        raise
                else:
                    state = _state_value(sandbox.state)
                    if state != "pausing":
                        return state
                await asyncio.sleep(delay)
                delay = min(delay * 2, 2.0)

    def _create_params(self) -> Any:
        """Build Daytona create params from initialized workspace config.

        Snapshot/image/language/TTL are not exposed here; Daytona
        defaults apply. Auto-stop is forwarded only when explicitly
        configured. AgentScope sets ``public=False`` explicitly and
        uses its own manager TTL.
        """
        from daytona import CreateSandboxFromSnapshotParams

        labels = {
            METADATA_WORKSPACE_ID_KEY: self.workspace_id,
            **self.sandbox_metadata,
        }
        kwargs: dict[str, Any] = {
            "labels": labels,
            "public": False,
        }
        if self.env:
            kwargs["env_vars"] = self.env
        if self.os_user is not None:
            kwargs["os_user"] = self.os_user
        if self.auto_stop_interval is not None:
            kwargs["auto_stop_interval"] = self.auto_stop_interval
        return CreateSandboxFromSnapshotParams(**kwargs)

    # ── internals: SDK paths / bootstrap ────────────────────────

    async def _derive_sdk_paths(self) -> None:
        """Derive gateway paths from Daytona SDK path APIs.

        Daytona docs show common ``/home/daytona`` examples, but the
        SDK is the source of truth. AgentScope's shared workspace layout
        derives from ``self.workdir`` via :class:`WorkspaceBase`; only
        Daytona-specific gateway/runtime paths are set here.
        """
        self.workdir = await self._sandbox.get_work_dir()
        self._user_home = await self._sandbox.get_user_home_dir()

        self._gateway_home = posixpath.join(
            self._user_home,
            GATEWAY_HOME_NAME,
        )
        self._uv_bin = posixpath.join(self._user_home, ".local", "bin", "uv")

    def _bootstrap_commands(self) -> list[str]:
        """Provisioning commands for a fresh Daytona sandbox.

        The shared sandbox base runs these only when the gateway script
        is missing, then uploads the glob helper and gateway script.
        Every step is idempotent so an interrupted bootstrap re-runs
        cleanly. Path anchors come from the Daytona SDK, so the sequence
        does not assume a fixed OS user or home directory.

        ``--no-deps`` on agentscope is mandatory for the same reason as
        E2B: the gateway only imports :class:`agentscope.mcp.MCPClient`,
        whose transitive needs are already covered by the gateway base
        requirements. Pulling the full dependency tree would make first
        bootstrap slower and more fragile in minimal snapshots.

        Returns:
            `list[str]`:
                Shell command strings executed in order through
                ``["sh", "-c", command]``.
        """
        pip_pkgs = list(_GATEWAY_BASE_REQUIREMENTS) + list(self.extra_pip)
        # Quote every requirement so entries with spaces or shell
        # metacharacters cannot break the command or become an injection
        # vector inside the sandbox.
        pip_args = " ".join(shlex.quote(pkg) for pkg in pip_pkgs)
        uv_install_dir = f"{self._user_home}/.local/bin"

        return [
            # 1. Refresh system CAs and install curl and ripgrep. Daytona
            #    snapshots may run as non-root users, so use sudo here
            #    and avoid assuming the SDK-selected OS user is root.
            "sudo apt-get update -qq "
            "&& sudo apt-get install -y --no-install-recommends "
            "curl ca-certificates ripgrep "
            "&& sudo update-ca-certificates "
            "&& sudo rm -rf /var/lib/apt/lists/*",
            # 2. Astral uv — same shell installer as Docker/E2B. The
            #    SDK-reported user home is the install root so we do not
            #    assume /home/daytona or any fixed OS user.
            f"curl -LsSf https://astral.sh/uv/{UV_VERSION}/install.sh "
            f"| env UV_INSTALL_DIR={shlex.quote(uv_install_dir)} "
            f"INSTALLER_NO_MODIFY_PATH=1 sh",
            # 3. Gateway venv + base requirements.
            f"{shlex.quote(self._uv_bin)} venv "
            f"{shlex.quote(self._gateway_venv)}",
            f"{shlex.quote(self._uv_bin)} pip install --python "
            f"{shlex.quote(self._gateway_python)} {pip_args}",
            # 4. agentscope itself.
            f"{shlex.quote(self._uv_bin)} pip install --python "
            f"{shlex.quote(self._gateway_python)} --no-deps 'agentscope'",
        ]


# ── SDK response helpers ──────────────────────────────────────────


def _validate_auto_stop_interval(interval: int | None) -> None:
    """Validate the provider policy before provisioning a sandbox."""
    if interval is None:
        return
    if isinstance(interval, bool) or not isinstance(interval, int):
        raise TypeError("auto_stop_interval must be None or an integer.")
    if interval < 0:
        raise ValueError("auto_stop_interval must be non-negative.")


def _state_value(state: Any) -> str:
    """Normalize SDK enum/string sandbox states."""
    value = getattr(state, "value", state)
    return "" if value is None else str(value).lower()


def _candidate_sort_key(sandbox: Any) -> str:
    """Newest-first sort key for duplicate SDK candidates."""
    return str(
        sandbox.last_activity_at
        or sandbox.updated_at
        or sandbox.created_at
        or sandbox.id,
    )
