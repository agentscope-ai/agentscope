# -*- coding: utf-8 -*-
"""Workspace binding and lifetime for local FinShield execution."""
import asyncio
import hashlib
import os
from typing import Any

from ...workspace import FinShieldWorkspace
from ...workspace._finshield._discovery import workspace_root
from ._base import IsolationPolicy, WorkspaceManagerBase


class FinShieldWorkspaceManager(WorkspaceManagerBase):
    """Manage local workspaces without changing native authorization.

    Workspace directories organize data; the selected FinShield policy owns
    access. Directory separation is not a claim of cross-user kernel isolation.

    Args:
        basedir: Workspace parent override; defaults to the app data directory.
        executable: CLI override; otherwise discover the installation.
        policy_path: Custom policy override; otherwise use workspace defaults.
        python: Interpreter override; defaults to this Python environment.
        isolation: Existing AgentScope workspace assignment policy.
        workspace_options: Other FinShieldWorkspace options, such as skills
            and default local stdio MCPs.
    """

    def __init__(
        self,
        basedir: str | None = None,
        *,
        executable: str | None = None,
        policy_path: str | None = None,
        python: str | None = None,
        isolation: IsolationPolicy = IsolationPolicy.PER_AGENT,
        **workspace_options: Any,
    ) -> None:
        super().__init__(isolation=isolation)
        self._basedir = os.path.abspath(basedir or workspace_root())
        self._options = {
            "executable": executable,
            "policy_path": policy_path,
            "python": python,
            **workspace_options,
        }
        self._cache: dict[str, tuple[str, FinShieldWorkspace]] = {}

    async def get_workspace(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        workspace_id: str | None = None,
    ) -> FinShieldWorkspace:
        """Resolve an owner-bound workspace using the manager gate."""
        key = workspace_id or await self.assign_workspace_id(
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        async with self._workspace_lock(key):
            if key in self._cache:
                owner, workspace = self._cache[key]
                if owner != user_id:
                    raise PermissionError("Workspace belongs to another user")
                return workspace
            # Opaque ids become directory components, never literal paths.
            component = hashlib.blake2b(
                f"{len(user_id)}:{user_id}{key}".encode(),
                digest_size=16,
            ).hexdigest()
            workspace = FinShieldWorkspace(
                workspace_id=key,
                workdir=os.path.join(self._basedir, component),
                **self._options,
            )
            try:
                await workspace.initialize()
            except BaseException:
                await self._dispose_uninitialized(workspace)
                raise
            self._cache[key] = (user_id, workspace)
            return workspace

    async def close(self, workspace_id: str) -> None:
        """Close one workspace's processes, retaining persisted files."""
        async with self._workspace_lock(workspace_id):
            entry = self._cache.get(workspace_id)
            if entry is not None:
                await entry[1].close()
                del self._cache[workspace_id]

    async def close_all(self) -> None:
        """Release all currently tracked workspaces."""
        await asyncio.gather(*(self.close(key) for key in list(self._cache)))
