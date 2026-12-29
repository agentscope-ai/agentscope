# -*- coding: utf-8 -*-
"""Reuse AgentScope's MCP client with a native confined stdio launcher."""
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from mcp import stdio_client, StdioServerParameters
from pydantic import PrivateAttr

from ...mcp import MCPClient, StdioMCPConfig
from ._finshield_backend import FinShieldBackend, worker_source
from ._platform import Runtime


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
        with self.backend.runtime_context() as runtime:
            async with self._runtime_transport(runtime) as transport:
                yield transport

    @asynccontextmanager
    async def _runtime_transport(self, runtime: Runtime) -> AsyncIterator[Any]:
        config = self.mcp_config
        if not isinstance(config, StdioMCPConfig):
            raise ValueError("FinShield supports local stdio MCP only")
        values = {
            "command": [config.command, *(config.args or [])],
            "workdir": str(config.cwd) if config.cwd else self.backend.workdir,
            "env": config.env or {},
        }
        environment = runtime.environment()
        path = None
        if self.backend.runtime.platform == "win32":
            environment[
                "AGENTSCOPE_FINSHIELD_MCP_REQUEST"
            ] = self.backend.payload(**values).decode("utf-8")
            arguments = ["--mcp-env"]
        else:
            path, digest = self.backend.request(**values)
            arguments = ["--mcp-file", path, digest]
        argv = runtime.argv(
            worker_source(),
            arguments,
            live=True,
        )
        try:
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
        finally:
            if path is not None:
                Path(path).unlink(missing_ok=True)
