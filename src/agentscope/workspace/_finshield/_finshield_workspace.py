# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""FinShield native workspace with shared AgentScope resource semantics."""
import os
from typing import AsyncIterator, Literal

from ...mcp import MCPClient, StdioMCPConfig
from ...skill import Skill
from ...tool import Bash, Edit, Glob, Grep, PowerShell, Read, ToolBase, Write
from .._base import DEFAULT_MAX_EXTRACTED_BYTES, WorkspaceBase
from ._finshield_backend import FinShieldBackend
from ._mcp import ConfinedMCPClient


class FinShieldWorkspace(WorkspaceBase):
    """Use an installed FinShield runtime on Windows, macOS or Linux.

    The caller prepares authorization and selects an existing native policy.
    This class neither installs FinShield nor changes host permissions.

    Args:
        executable: Custom CLI path; otherwise discover the installed runtime.
        policy_path: Custom policy; otherwise use the prepared Windows policy
            or an application-specific Unix policy/default.
        python: Interpreter override; defaults to this Python environment.
        workdir: Data directory override; otherwise allocate an app workspace.
        workspace_id: Existing workspace identifier, or a new generated id.
        default_mcps: Local stdio MCP declarations, instantiated per session.
        skill_paths: Native skill directories readable under the policy.
        request_timeout: CLI transport budget for non-command operations.
        max_live_stateful_mcps: Existing Workspace MCP capacity limit.
    """

    is_alive: bool

    def __init__(
        self,
        *,
        executable: str | None = None,
        policy_path: str | None = None,
        python: str | None = None,
        workdir: str | None = None,
        workspace_id: str | None = None,
        default_mcps: list[MCPClient] | None = None,
        skill_paths: list[str] | None = None,
        request_timeout: float = 30.0,
        max_live_stateful_mcps: int | None = None,
    ) -> None:
        super().__init__(
            workspace_id=workspace_id,
            default_mcps=default_mcps,
            skill_paths=skill_paths,
            max_live_stateful_mcps=max_live_stateful_mcps,
        )
        for client in self.default_mcps:
            self._check_mcp(client)
        self._configured_backend = FinShieldBackend(
            executable=executable,
            policy_path=policy_path,
            python=python,
            workdir=workdir,
            request_timeout=request_timeout,
        )
        self.workdir = self._configured_backend.workdir
        self._helper_path: str | None = None

    @property
    def _python_command(self) -> str:
        """Use the selected protected interpreter for resource operations."""
        return self._configured_backend.runtime.python

    @staticmethod
    def _check_mcp(client: MCPClient) -> None:
        if not isinstance(client.mcp_config, StdioMCPConfig):
            raise ValueError("FinShield supports local stdio MCP only")

    async def _initialize_files(self) -> None:
        result = await self._configured_backend._invoke(
            "initialize",
            [
                self._data_dir,
                self._skills_dir,
                self._sessions_dir,
            ],
        )
        self._helper_path = result["glob_helper"]

    async def initialize(self) -> None:
        """Establish native execution and materialize workspace resources."""
        if self.is_alive:
            return
        self._backend = self._configured_backend
        try:
            await self._initialize_files()
            self._mcp_specs = await self._restore_mcp_specs()
            for clients in self._mcp_specs.values():
                for client in clients:
                    self._check_mcp(client)
            if self.skill_paths:
                await self._configured_backend._invoke(
                    "seed_skills",
                    [self._skill_seed_dir, self.skill_paths],
                )
            self.is_alive = True
        except BaseException:
            self._backend = None
            raise

    async def get_instructions(self) -> str:
        """Describe actual local execution without claiming a VM boundary."""
        return (
            f"Tools execute through the selected FinShield native policy. "
            f"The workspace is {self.workdir}. Files persist after close. "
            "The configured policy determines file and network access."
        )

    async def list_tools(self) -> list[ToolBase]:
        """Bind every builtin to the same native backend and interpreter."""
        backend = self.get_backend()
        shell: ToolBase = (
            PowerShell(cwd=self.workdir, backend=backend)
            if os.name == "nt"
            else Bash(cwd=self.workdir, backend=backend)
        )
        return [
            shell,
            Edit(backend=backend),
            Glob(
                backend=backend,
                glob_helper_path=self._helper_path,
                python_executable=self._python_command,
            ),
            Grep(backend=backend),
            Read(backend=backend),
            Write(backend=backend),
        ]

    async def _connect_mcp(
        self,
        spec: MCPClient,
        agent_id: str,
        session_id: str,
    ) -> MCPClient:
        del agent_id, session_id
        self._check_mcp(spec)
        client = ConfinedMCPClient.model_validate(spec.model_dump(mode="json"))
        client.bind(self._configured_backend)
        await client.connect()
        return client

    async def add_mcp(
        self,
        mcp_client: MCPClient,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> MCPClient:
        """Register original config while connecting only through FinShield."""
        self._check_mcp(mcp_client)
        self.get_backend()
        scope = (agent_id or "", session_id or "")
        async with self._mcp_lookup_lock(None, scope):
            if any(
                client.name == mcp_client.name
                for client in self._declared_specs(*scope)
            ):
                raise ValueError(f"MCP {mcp_client.name!r} already exists")
            live = mcp_client
            if mcp_client.enabled:
                await self._enforce_mcp_capacity(*scope, mcp_client)
                live = await self._connect_mcp(mcp_client, *scope)
                self._mcp_instances.setdefault(scope, {})[live.name] = live
            try:
                await self._append_mcp_spec(scope, mcp_client)
            except BaseException:
                self._mcp_instances.get(scope, {}).pop(live.name, None)
                if live is not mcp_client:
                    await live.close()
                raise
            return live

    async def remove_mcp(
        self,
        name: str,
        *,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        """Close the protected session and persist declaration removal."""
        scope = (agent_id or "", session_id or "")
        async with self._mcp_lock, self._mcp_config_lock:
            live = self._mcp_instances.get(scope, {}).get(name)
            if live is not None:
                await self._close_mcp_instance(live)
            self._mcp_instances.get(scope, {}).pop(name, None)
            self._mcp_catalogs.get(scope, {}).pop(name, None)
            self._mcp_specs[scope] = [
                client
                for client in self._declared_specs(*scope)
                if client.name != name
            ]
            await self._save_mcp_file()

    async def list_skills(self, *, agent_id: str | None = None) -> list[Skill]:
        """Use AgentScope's native skill implementation inside confinement."""
        self.get_backend()
        self._refuse_purged(agent_id)
        rows = await self._configured_backend._invoke(
            "list_skills",
            [],
            agent_id=agent_id,
        )
        return [Skill(**row) for row in rows]

    async def add_skill(
        self,
        skill_path: str,
        *,
        agent_id: str | None = None,
    ) -> None:
        """Copy skill files using the protected native filesystem backend."""
        self.get_backend()
        self._refuse_purged(agent_id)
        async with self._skill_lock:
            await self._configured_backend._invoke(
                "add_skill",
                [skill_path],
                agent_id=agent_id,
            )

    async def add_skill_archive(
        self,
        stream: AsyncIterator[bytes],
        fmt: Literal["zip", "tar", "tar.gz"],
        dir_name: str,
        max_extracted_bytes: int = DEFAULT_MAX_EXTRACTED_BYTES,
        *,
        agent_id: str | None = None,
    ) -> None:
        """Use native archive installation; transport buffers input bytes."""
        self.get_backend()
        self._refuse_purged(agent_id)
        data = b"".join([chunk async for chunk in stream])
        async with self._skill_lock:
            await self._configured_backend._invoke(
                "add_skill_archive",
                [data, fmt, dir_name, max_extracted_bytes],
                agent_id=agent_id,
            )

    async def remove_skill(
        self,
        name: str,
        *,
        agent_id: str | None = None,
    ) -> None:
        """Remove the skill and its native index inside confinement."""
        self.get_backend()
        self._refuse_purged(agent_id)
        async with self._skill_lock:
            await self._configured_backend._invoke(
                "remove_skill",
                [name],
                agent_id=agent_id,
            )

    async def close(self) -> None:
        """Release owned MCP processes; retain user workspace files."""
        async with self._mcp_lock:
            await self._close_all_mcp_instances()
            self._mcp_listing_scopes.clear()
            self._mcp_last_used.clear()
        self.is_alive = False
        self._backend = None

    async def reset(self) -> None:
        """Remove AgentScope resources, preserving the workdir itself."""
        backend = self.get_backend()
        async with self._mcp_lock, self._mcp_config_lock, self._skill_lock:
            await self._close_all_mcp_instances()
            self._mcp_specs.clear()
            self._mcp_catalogs.clear()
            self._mcp_listing_scopes.clear()
            self._equipped_partitions.clear()
            for path in (
                self._sessions_dir,
                self._data_dir,
                self._skills_dir,
                self._mcp_file,
            ):
                await backend.delete_path(path)
