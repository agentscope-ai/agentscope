# -*- coding: utf-8 -*-
"""Reuse AgentScope's MCP client with a native confined stdio launcher."""
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import stdio_client, StdioServerParameters
from pydantic import PrivateAttr

from ...mcp import MCPClient, StdioMCPConfig
from ._finshield_backend import FinShieldBackend, worker_source


class ConfinedMCPClient(MCPClient):
    """Keep the original declaration; replace only its live stdio transport."""

    _backend: FinShieldBackend = PrivateAttr()

    @property
    def backend(self) -> FinShieldBackend:
        """The backend owning this session's protected launch."""
        return self._backend

    def bind(self, backend: FinShieldBackend) -> None:
        """Bind transport authority without persisting wrapper commands."""
        self._backend = backend

    def _create_stdio_transport(self) -> AbstractAsyncContextManager[Any]:
        """Match the base client context-manager factory."""
        return self._transport()

    @asynccontextmanager
    async def _transport(self) -> AsyncIterator[Any]:
        config = self.mcp_config
        if not isinstance(config, StdioMCPConfig):
            raise ValueError("FinShield supports local stdio MCP only")
        payload = self.backend.payload(
            command=[config.command, *(config.args or [])],
            workdir=str(config.cwd) if config.cwd else self.backend.workdir,
            env=config.env or {},
        )
        argv = self.backend.runtime.argv(
            worker_source(),
            ["--mcp-env"],
            live=True,
        )
        environment = self.backend.runtime.environment()
        environment["AGENTSCOPE_FINSHIELD_MCP_REQUEST"] = payload.decode(
            "utf-8",
        )
        async with stdio_client(
            StdioServerParameters(
                command=argv[0],
                args=argv[1:],
                env=environment,
                cwd=str(Path(self.backend.runtime.python).parent),
                encoding="utf-8",
                encoding_error_handler=config.encoding_error_handler,
            ),
        ) as transport:
            yield transport
