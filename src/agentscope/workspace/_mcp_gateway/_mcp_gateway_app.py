# -*- coding: utf-8 -*-
"""In-workspace MCP gateway — FastAPI router over agentscope MCPClients.

Runs inside the workspace environment as a standalone script. It starts
with an empty registry and never reads the workspace's ``.mcp`` file:
the workspace is the authority on which MCPs exist, and registers them
here on demand. Boot cost is therefore independent of how many agents
or sessions the workspace has accumulated. Authentication is optional —
sandboxes sharing a host network namespace can enable a bearer token to
prevent cross-workspace gateway access.

Endpoints::

    GET    /health
    GET    /mcps                       # [MCPClient.model_dump(), ...]
    POST   /mcps                       # body: MCPClient.model_dump()
                                       #   (+ optional runtime_headers)
    DELETE /mcps/{name}
    PUT    /mcps/{name}/runtime-headers
    GET    /mcps/{name}/tools
    GET    /mcps/{name}/tool-catalog     # always includes disabled tools
    POST   /mcps/{name}/tools          # body: {tool: name, arguments: {...}}
    POST   /mcps/{name}/tools/{tool}   # body: {arguments: {...}}

Every endpoint except ``/health`` takes ``?agent_id=&session_id=``.
Upstream sessions are kept per agent, session and MCP name, so two
sessions running the same MCP get independent state (browser cookies,
login state) and one closing its client never disturbs the other.

The absolute import for ``agentscope.mcp`` avoids loading
``agentscope.workspace.__init__`` (which pulls in skill/tool trees the
gateway does not need).
"""

import argparse
import asyncio
import hashlib
import json
import itertools
import re
import secrets
from typing import Any

import anyio
import mcp.types
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse

from agentscope.mcp import MCPClient
from agentscope.tool import MCPTool


class _State:
    """Mutable runtime state shared by FastAPI routes."""

    def __init__(self) -> None:
        self.clients: dict[tuple[str, str], dict[str, MCPClient]] = {}
        self.lock = asyncio.Lock()
        self.registration_ids: dict[tuple[str, str, str], str] = {}
        # One watermark per host process, including DELETE-before-POST.
        self.retired: dict[str, int] = {}


async def _close_client(client: MCPClient) -> None:
    """Protect upstream cleanup from request or shutdown cancellation."""
    if client.is_stateful and client.is_connected:
        with anyio.CancelScope(shield=True):
            await client.close()


async def _build_client(
    spec: dict[str, Any],
    runtime_headers: dict[str, str] | None = None,
) -> MCPClient:
    """Validate a spec into an ``MCPClient``, connect if stateful,
    and prime its tool cache. Failed or cancelled discovery closes the
    acquired stateful connection before propagating the error.

    ``runtime_headers`` are applied before connecting: a rotated
    credential has to be in place for the handshake below, and it is
    not part of ``spec`` because it must never be persisted.
    """
    client = MCPClient.model_validate(spec)
    if runtime_headers:
        await client.set_runtime_headers(runtime_headers)
    if client.is_stateful:
        await client.connect()
    try:
        await client.list_raw_tools()
    except BaseException:
        # Until discovery succeeds the registry cannot close this client.
        await _close_client(client)
        raise
    return client


def _build_app(  # pylint: disable=too-many-statements
    state: _State,
    auth_token: str | None = None,
    instance_nonce: str | None = None,
) -> FastAPI:
    """Build the FastAPI app with all routes wired against ``state``."""
    if not callable(MCPTool.__dict__.get("bind_for_dispatch")):
        raise RuntimeError(
            "Gateway requires MCPTool bound dispatch. Rebuild the sandbox "
            "with the matching AgentScope runtime.",
        )
    app = FastAPI(title="agentscope-workspace-mcp-gateway")
    # Give registrations from older hosts identities in one gateway namespace.
    gateway_owner = secrets.token_hex(16)
    gateway_sequence = itertools.count(1)

    def _lookup(
        agent_id: str,
        session_id: str,
        name: str,
        registration_id: str | None = None,
    ) -> MCPClient:
        """Resolve the client and check its identity before dispatch."""
        client = state.clients.get((agent_id, session_id), {}).get(name)
        if client is None:
            raise HTTPException(
                404,
                f"{name!r} not found for agent={agent_id!r} "
                f"session={session_id!r}",
            )
        if registration_id is not None and registration_id != (
            state.registration_ids.get((agent_id, session_id, name))
        ):
            raise HTTPException(
                409,
                "MCP registration changed. Refresh tools.",
            )
        return client

    def _scope(agent_id: str, session_id: str, name: str) -> str:
        client = _lookup(agent_id, session_id, name)
        nonce = state.registration_ids[agent_id, session_id, name]
        # pylint: disable-next=protected-access
        return f"{nonce}.{client._runtime_headers_generation}"

    def _binding(scope: str, definition: mcp.types.Tool) -> str:
        raw = json.dumps(definition.model_dump(mode="json"), sort_keys=True)
        return f"{scope}.{hashlib.sha256(raw.encode()).hexdigest()}"

    def registration_key(value: str) -> tuple[str, int]:
        if not re.fullmatch(r"[0-9a-f]{32}-[0-9]+:[1-9][0-9]{0,19}", value):
            raise HTTPException(400, "Invalid registration ID.")
        owner, sequence = value.split(":")
        return owner, int(sequence)

    def retire(value: str) -> None:
        owner, sequence = registration_key(value)
        state.retired[owner] = max(sequence, state.retired.get(owner, 0))

    if auth_token:

        @app.middleware("http")
        async def _auth_middleware(request: Request, call_next: Any) -> Any:
            if request.url.path == "/health":
                return await call_next(request)
            header = request.headers.get("authorization", "")
            expected = f"Bearer {auth_token}"
            valid = (
                header.isascii()
                and expected.isascii()
                and secrets.compare_digest(header, expected)
            )
            if not valid:
                return PlainTextResponse(
                    "invalid gateway token",
                    status_code=401,
                )
            return await call_next(request)

    @app.get("/health", response_model=None)
    async def _health() -> Any:
        # The standalone script advertises its own wire protocol.
        payload = {"status": "ok", "protocol_version": 1}
        if instance_nonce is not None:
            payload["instance_nonce"] = instance_nonce
        return payload

    @app.get("/mcps")
    async def _list_mcps(
        agent_id: str = "",
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        return [
            {
                **c.model_dump(mode="json"),
                "registration_id": state.registration_ids[
                    (agent_id, session_id, c.name)
                ],
            }
            for c in state.clients.get((agent_id, session_id), {}).values()
        ]

    @app.post("/mcps")
    async def _add_mcp(
        request: Request,
        agent_id: str = "",
        session_id: str = "",
        registration_id: str = "",
    ) -> dict[str, Any]:
        body = await request.json()
        runtime_headers = body.pop("runtime_headers", None)
        name = body.get("name", "")
        if not name:
            raise HTTPException(400, "name required")
        async with state.lock:
            key = (agent_id, session_id, name)
            if registration_id:
                owner, sequence = registration_key(registration_id)
                if state.registration_ids.get(key) == registration_id:
                    return {"ok": True}
                if sequence <= state.retired.get(owner, 0):
                    raise HTTPException(410, "Registration attempt expired.")
            scope = (agent_id, session_id)
            if name in state.clients.get(scope, {}):
                if registration_id:
                    retire(registration_id)
                raise HTTPException(
                    409,
                    f"{name!r} already exists for agent={agent_id!r} "
                    f"session={session_id!r}",
                )
            try:
                client = await _build_client(body, runtime_headers)
                state.clients.setdefault(scope, {})[name] = client
                state.registration_ids[key] = (
                    registration_id
                    or f"{gateway_owner}-0:{next(gateway_sequence)}"
                )
            except HTTPException:
                raise
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            except Exception as e:  # noqa: BLE001
                raise HTTPException(500, f"connect failed: {e}") from e
            finally:
                if registration_id and key not in state.registration_ids:
                    retire(registration_id)
        return {"ok": True}

    async def remove_registration(
        agent_id: str,
        session_id: str,
        name: str,
    ) -> None:
        client = _lookup(agent_id, session_id, name)
        # Keep the client and its registration ID available for either
        # DELETE route to retry if closing the upstream fails.
        await _close_client(client)
        registration_id = state.registration_ids.pop(
            (agent_id, session_id, name),
            None,
        )
        if registration_id:
            retire(registration_id)
        del state.clients[(agent_id, session_id)][name]
        if not state.clients[(agent_id, session_id)]:
            del state.clients[(agent_id, session_id)]

    @app.delete("/mcps/{name}/registrations/{registration_id}")
    async def _cancel_registration(
        name: str,
        registration_id: str,
        agent_id: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        async with state.lock:
            retire(registration_id)
            if (
                state.registration_ids.get((agent_id, session_id, name))
                == registration_id
            ):
                await remove_registration(agent_id, session_id, name)
        return {"ok": True}

    @app.delete("/mcps/{name}")
    async def _remove_mcp(
        name: str,
        agent_id: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        async with state.lock:
            await remove_registration(agent_id, session_id, name)
        return {"ok": True}

    @app.put("/mcps/{name}/runtime-headers", status_code=204)
    async def _set_runtime_headers(
        name: str,
        request: Request,
        agent_id: str = "",
        session_id: str = "",
        registration_id: str | None = None,
    ) -> Response:
        """Replace live headers without rebuilding the MCP client."""
        body = await request.json()
        headers = body.get("headers") if isinstance(body, dict) else None
        if not isinstance(headers, dict):
            raise HTTPException(
                400,
                "headers must be a JSON object",
            )
        try:
            async with state.lock:
                client = _lookup(agent_id, session_id, name, registration_id)
                await client.set_runtime_headers(headers)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return Response(status_code=204)

    @app.get("/mcps/{name}/tools")
    async def _list_tools(
        name: str,
        agent_id: str = "",
        session_id: str = "",
        with_bindings: bool = False,
        include_disabled: bool = False,
        registration_id: str | None = None,
    ) -> Any:
        client = _lookup(agent_id, session_id, name, registration_id)
        scope = _scope(agent_id, session_id, name) if with_bindings else None
        list_all = getattr(client, "list_all_raw_tools", None)
        if include_disabled and list_all is not None:
            raw = await list_all()
        else:
            raw = await client.list_raw_tools()
        tools = [t.model_dump(mode="json") for t in raw]
        if scope is None:
            return tools
        if scope != _scope(agent_id, session_id, name):
            raise HTTPException(409, "MCP target changed during lookup")
        return {
            "tools": tools,
            "bindings": {t.name: _binding(scope, t) for t in raw},
        }

    @app.post("/mcps/{name}/approved-tools")
    @app.post("/mcps/{name}/approved-tools/{tool}")
    async def _call_approved_tool(
        name: str,
        request: Request,
        tool: str | None = None,
        registration_id: str | None = None,
        agent_id: str = "",
        session_id: str = "",
    ) -> dict[str, Any]:
        body = await request.json()
        if tool is None:
            tool = body.get("tool")
        if not isinstance(tool, str):
            raise HTTPException(422, "Missing tool name.")
        expected = body.get("binding")
        client = _lookup(agent_id, session_id, name, registration_id)
        scope = _scope(agent_id, session_id, name)
        if not isinstance(expected, str) or not expected.startswith(
            f"{scope}.",
        ):
            raise HTTPException(409, "The approved MCP registration changed")
        # Refresh even when an upstream does not notify on catalog changes.
        list_all = getattr(client, "list_all_raw_tools", client.list_raw_tools)
        raw = await list_all()
        if not any(t.name == tool for t in raw):
            raise HTTPException(409, "The approved MCP tool is unavailable")
        resolved = await client.get_tool(tool)
        if (
            scope != _scope(agent_id, session_id, name)
            # Compare the descriptor of the instance we are about to invoke.
            # pylint: disable-next=protected-access
            or expected != _binding(scope, resolved._tool)
        ):
            raise HTTPException(409, "The approved MCP target changed")
        resolved.stream_progress = False
        bound = resolved.bind_for_dispatch()
        chunk = await bound(**(body.get("arguments") or {}))
        return {"chunk": chunk.model_dump(mode="json")}

    @app.get("/mcps/{name}/tool-catalog")
    async def _tool_catalog(
        name: str,
        agent_id: str = "",
        session_id: str = "",
        registration_id: str | None = None,
        with_bindings: bool = False,
    ) -> Any:
        client = _lookup(agent_id, session_id, name, registration_id)
        list_all = getattr(client, "list_all_raw_tools", None)
        if list_all is None:
            raise HTTPException(
                501,
                "Update the sandbox AgentScope package and restart the "
                "gateway to list disabled tools.",
            )
        return await _list_tools(
            name,
            agent_id,
            session_id,
            with_bindings=with_bindings,
            include_disabled=True,
            registration_id=registration_id,
        )

    @app.post("/mcps/{name}/tools")
    async def _call_tool_by_name(
        name: str,
        tool: str = Body(...),
        arguments: dict[str, Any] = Body(default_factory=dict),
        agent_id: str = "",
        session_id: str = "",
        registration_id: str | None = None,
    ) -> dict[str, Any]:
        client = _lookup(agent_id, session_id, name, registration_id)
        return await _dispatch(client, tool, arguments)

    @app.post("/mcps/{name}/tools/{tool}")
    async def _call_tool(
        name: str,
        tool: str,
        request: Request,
        agent_id: str = "",
        session_id: str = "",
        registration_id: str | None = None,
    ) -> dict[str, Any]:
        body = await request.json()
        client = _lookup(agent_id, session_id, name, registration_id)
        return await _dispatch(client, tool, body.get("arguments") or {})

    async def _dispatch(
        client: MCPClient,
        tool: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            tool_obj = await client.get_tool(tool)
            # Sandbox calls return only the final result in this gateway.
            tool_obj.stream_progress = False
            chunk = await tool_obj(**arguments)
        except ValueError as e:
            raise HTTPException(404, str(e)) from e
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, str(e)) from e
        return {"chunk": chunk.model_dump(mode="json")}

    return app


async def _run(
    port: int,
    auth_token: str | None = None,
    instance_nonce: str | None = None,
) -> None:
    """Start uvicorn on an empty registry, clean up upstreams on exit."""
    state = _State()
    app = _build_app(
        state,
        auth_token=auth_token,
        instance_nonce=instance_nonce,
    )
    print(f"[gateway] serving on :{port}", flush=True)

    import uvicorn

    uvi_cfg = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(uvi_cfg)
    try:
        await server.serve()
    finally:
        for by_name in state.clients.values():
            for client in by_name.values():
                try:
                    await _close_client(client)
                except Exception:  # noqa: BLE001
                    # A failed close must not strand the remaining clients.
                    continue


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="In-workspace MCP gateway (FastAPI)",
    )
    # Accepted and ignored — kept so an image shipping an older
    # launch command still starts.
    parser.add_argument("--config", default=None)
    parser.add_argument("--port", type=int, default=5600)
    parser.add_argument("--auth-token")
    parser.add_argument("--instance-nonce")
    args = parser.parse_args()
    asyncio.run(
        _run(
            args.port,
            auth_token=args.auth_token,
            instance_nonce=args.instance_nonce,
        ),
    )


if __name__ == "__main__":
    main()
