# -*- coding: utf-8 -*-
"""Workspace router — manage MCP clients and skills on a workspace."""
import asyncio
import mimetypes
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from ..deps import (
    get_allowed_stdio_commands,
    get_current_user_id,
    get_skill_hubs,
    get_storage,
    get_workspace_service,
)
from ..hub import SkillHubBase
from .._service import WorkspaceService, WorkspaceStatus
from .._service._workspace import (
    FileEditAccess,
    SkillUploadError,
    TextFileSaveRequest,
    TextFileSnapshot,
    UploadManifest,
)
from ..storage import MCPRecord, StorageBase
from ...mcp import MCPClient
from ...mcp._config import DEFAULT_HTTP_TIMEOUT
from ...skill import Skill
from ...workspace import AgentPurgedError
from ...workspace._base import (
    MCPConcurrentMutationError,
    MCPPersistenceError,
    mcp_management_deadline,
)
from ...workspace._gateway_client import GatewayCatalogUnavailableError
from ...workspace._sandboxed_base import SandboxedWorkspaceBase
from ._media_types import WORKSPACE_INLINE_MEDIA_TYPES
from ._schema import (
    AddFromLibraryRequest,
    AddFromLibraryResponse,
    AddSkillsFromLibraryRequest,
    DirectoryEntry,
    DirectoryListing,
    DownloadTokenResponse,
    MCPClientStatus,
    SetMCPEnabledRequest,
    ToolInfo,
    UpdateMCPToolRequest,
)
from ..._utils._common import _describe_exception

workspace_router = APIRouter(prefix="/workspace", tags=["workspace"])

# ---------------------------------------------------------------------------
# MCP endpoints
# ---------------------------------------------------------------------------


# Environment variables that can hijack executable resolution or inject code
# into an allowlisted stdio subprocess (e.g. via ``npx``, ``uvx``, ``python``).
_BLOCKED_STDIO_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "DYLD_FRAMEWORK_PATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "NODE_OPTIONS",
        "BASH_ENV",
        "ZDOTDIR",
        "RUBYOPT",
        "PERL5OPT",
        "PERL5LIB",
        "IFS",
    },
)


def _stdio_rejection_reason(
    client: MCPClient,
    allowed: frozenset[str] | None,
) -> str | None:
    """Return the reason a stdio client cannot be added to the workspace."""
    config = client.mcp_config
    if allowed is None or config.type != "stdio_mcp":
        return None
    if config.command not in allowed:
        return (
            f"Stdio MCP command {config.command!r} is not in "
            "this service's allowed stdio commands."
        )
    if config.env:
        blocked = sorted(
            key for key in config.env if key.upper() in _BLOCKED_STDIO_ENV_KEYS
        )
        if blocked:
            joined = ", ".join(repr(key) for key in blocked)
            return (
                f"Stdio MCP environment variable(s) {joined} are not "
                "allowed when stdio command allowlisting is enabled."
            )
    return None


@workspace_router.get("/mcp")
async def list_mcps(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    include_disabled: bool = Query(False),
    declarations_only: bool = Query(False),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> list[MCPClientStatus]:
    """List session MCPs with a cached snapshot or live discovery."""
    scope = {"agent_id": agent_id, "session_id": session_id}

    async def _collect(
        client: MCPClient,
        connection_error: Exception | None = None,
    ) -> MCPClientStatus:
        base = client.model_dump()
        if connection_error is not None:
            return MCPClientStatus(
                **base,
                error=_describe_exception(connection_error),
            )
        if declarations_only or not client.enabled:
            catalog = workspace.get_mcp_catalog(client.name, **scope)
            return MCPClientStatus(
                **base,
                tools=[
                    ToolInfo(
                        **tool.model_dump(),
                        enabled=client.is_tool_selected(tool.raw_name),
                    )
                    for tool in catalog or []
                ],
                is_healthy=None if declarations_only else False,
                tool_catalog_read_only=True,
                tool_catalog_available=catalog is not None,
            )
        try:
            read_only = False
            if include_disabled:
                try:
                    async with mcp_management_deadline(
                        client,
                        "Tool discovery",
                        DEFAULT_HTTP_TIMEOUT,
                    ):
                        raw_tools = await client.list_all_raw_tools()
                except GatewayCatalogUnavailableError:
                    async with mcp_management_deadline(
                        client,
                        "Tool discovery",
                        DEFAULT_HTTP_TIMEOUT,
                    ):
                        raw_tools = await client.list_raw_tools()
                    read_only = True
            else:
                raw_tools = await client.list_raw_tools()
            summaries = client.summarize_tools(raw_tools)
            if include_disabled and not read_only:
                await workspace.remember_mcp_catalog(
                    client,
                    summaries,
                    **scope,
                )
            return MCPClientStatus(
                **base,
                is_healthy=True,
                tools=[
                    ToolInfo(
                        **summary.model_dump(),
                        input_schema=tool.input_schema,
                        enabled=client.is_tool_enabled(tool.name),
                    )
                    for tool, summary in zip(raw_tools, summaries)
                ],
                tool_catalog_read_only=read_only,
                tool_catalog_available=True,
            )
        except Exception as e:
            return MCPClientStatus(
                **base,
                is_healthy=False,
                error=_describe_exception(e),
            )

    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        if declarations_only:
            return [
                await _collect(spec)
                for spec in workspace.list_mcp_specs(**scope)
                if include_disabled or spec.enabled
            ]
        if include_disabled:
            try:
                rows = await workspace.list_mcp_status_clients(
                    **scope,
                    fallback_timeout=DEFAULT_HTTP_TIMEOUT,
                )
            except TimeoutError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc
            requests = (_collect(client, error) for client, error in rows)
        else:
            clients = await workspace.list_mcps(**scope)
            requests = (_collect(client) for client in clients)

        return list(await asyncio.gather(*requests))


@workspace_router.patch(
    "/mcp/{mcp_name}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def set_mcp_enabled(
    mcp_name: str,
    body: SetMCPEnabledRequest,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> None:
    """Update the session declaration even when the server is offline."""
    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        try:
            await workspace.set_mcp_enabled(
                mcp_name,
                body.enabled,
                agent_id=agent_id,
                session_id=session_id,
            )
        except KeyError as e:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"MCP {mcp_name!r} is not configured in this session.",
            ) from e
        except MCPPersistenceError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to persist the MCP server state.",
            ) from e


@workspace_router.patch(
    "/mcp/{mcp_name}/tools",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def set_mcp_tool_enabled(
    mcp_name: str,
    body: UpdateMCPToolRequest,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> None:
    """Update one raw MCP tool's state without rebuilding its connection."""
    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        try:
            client = await workspace.get_mcp_client(
                mcp_name,
                agent_id=agent_id,
                session_id=session_id,
                connect_if_missing=not isinstance(
                    workspace,
                    SandboxedWorkspaceBase,
                ),
                fallback_timeout=DEFAULT_HTTP_TIMEOUT,
            )
            if client is not None:
                async with mcp_management_deadline(
                    client,
                    "Tool discovery",
                    DEFAULT_HTTP_TIMEOUT,
                ):
                    tools = await client.list_all_raw_tools()
                await workspace.remember_mcp_catalog(
                    client,
                    client.summarize_tools(tools),
                    agent_id=agent_id,
                    session_id=session_id,
                )
        except MCPConcurrentMutationError as e:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(e),
            ) from e
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=_describe_exception(e),
            ) from e

        if client is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"MCP {mcp_name!r} is not configured in this session.",
            )
        if not any(tool.name == body.tool_name for tool in tools):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    f"Tool {body.tool_name!r} was not reported by MCP "
                    f"{mcp_name!r}."
                ),
            )

        try:
            await workspace.set_mcp_tool_enabled(
                mcp_name,
                body.tool_name,
                body.enabled,
                expected_client=client,
                agent_id=agent_id,
                session_id=session_id,
            )
        except MCPConcurrentMutationError as e:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(e),
            ) from e
        except MCPPersistenceError as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to persist the MCP tool state.",
            ) from e


@workspace_router.post("/mcp", status_code=status.HTTP_201_CREATED)
async def add_mcp(
    mcp: MCPClient,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    allowed: frozenset[str] | None = Depends(get_allowed_stdio_commands),
) -> None:
    """Add an MCP client to the session's workspace.

    The MCP is also recorded in the user's library, so one typed in by
    hand is reusable in the next session instead of being retyped. An
    existing record of the same name is left alone: the library is where
    that MCP is defined, and adding it to a second workspace must not
    silently redefine it.

    A stdio MCP runs ``command`` as a local process on the server. When
    ``allowed_stdio_commands`` is configured, the server checks the command
    and environment variable names before starting the process or storing
    the MCP. Blocked names such as ``PATH`` are matched case-insensitively.

    Raises:
        `HTTPException`: 403 for a disallowed stdio command or a blocked
            environment variable, 404 if the session does not exist, or
            409 if the name is already taken or the session is cleared
            before the add.
    """
    rejection = _stdio_rejection_reason(mcp, allowed)
    if rejection is not None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=rejection,
        )

    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        try:
            await workspace.add_mcp(
                mcp,
                agent_id=agent_id,
                session_id=session_id,
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(e),
            ) from e

    if await storage.get_mcp_by_name(user_id, mcp.name) is None:
        # No hub_id or card_id — this one has no card behind it, which
        # is what tells the library it cannot be re-keyed or upgraded.
        await storage.upsert_mcp(
            user_id,
            MCPRecord(user_id=user_id, client=mcp),
        )


@workspace_router.post(
    "/mcp/from-library",
    status_code=status.HTTP_201_CREATED,
)
async def add_mcps_from_library(
    body: AddFromLibraryRequest,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    allowed: frozenset[str] | None = Depends(get_allowed_stdio_commands),
) -> AddFromLibraryResponse:
    """Put MCPs the user has already installed into this workspace.

    The rendered config never leaves the server, so the client sends ids
    rather than configs — it has no way to reconstruct one.

    Entries already in the workspace are skipped. When the app sets
    ``allowed_stdio_commands``, it rejects new stdio entries with an
    unlisted command or a blocked environment variable. The server
    reports rejections and connection failures in ``failed`` and
    continues processing the remaining entries.
    """
    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        present = {
            client.name
            for client in workspace.list_mcp_specs(
                agent_id=agent_id,
                session_id=session_id,
            )
        }

        added: list[str] = []
        failed: dict[str, str] = {}
        for mcp_id in body.mcp_ids:
            record = await storage.get_mcp(user_id, mcp_id)
            if record is None:
                failed[mcp_id] = "Not in your library."
                continue
            if record.client.name in present:
                # Already there: not an error, just nothing to do.
                continue
            rejection = _stdio_rejection_reason(record.client, allowed)
            if rejection is not None:
                failed[record.client.name] = rejection
                continue
            try:
                await workspace.add_mcp(
                    record.client,
                    agent_id=agent_id,
                    session_id=session_id,
                )
            except MCPConcurrentMutationError:
                raise
            except Exception as e:
                failed[record.client.name] = _describe_exception(e)
                continue
            added.append(record.client.name)

    return AddFromLibraryResponse(added=added, failed=failed)


@workspace_router.delete(
    "/mcp/{mcp_name}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_mcp(
    mcp_name: str,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> None:
    """Remove an MCP client from the session's workspace by name."""
    async with workspace_service.open_mcp_session(
        user_id,
        agent_id,
        session_id,
    ) as workspace:
        await workspace.remove_mcp(
            mcp_name,
            agent_id=agent_id,
            session_id=session_id,
        )


# ---------------------------------------------------------------------------
# Skill endpoints
# ---------------------------------------------------------------------------


@workspace_router.get("/skill")
async def list_skills(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> list[Skill]:
    """Return all skills available in the session's workspace."""
    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    return await workspace.list_skills(agent_id=agent_id)


@workspace_router.post(
    "/skill/upload",
    status_code=status.HTTP_201_CREATED,
)
async def upload_skill(
    manifest: str = Form(
        description=(
            "JSON ``{entries: [{path, size}]}`` describing the parts, "
            "in the order they are sent."
        ),
    ),
    files: list[UploadFile] = File(description="The folder's files."),
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> None:
    """Install a skill from an uploaded folder.

    The parts are re-tarred on the fly and piped into the workspace, so
    the archive is never held whole. The manifest is what the client
    claims; every limit in it is re-checked here, and the byte counts
    are verified as the tar is built.
    """
    try:
        parsed = UploadManifest.model_validate_json(manifest)
        workspace_service.validate_manifest(parsed, len(files))
    except (ValidationError, SkillUploadError) as e:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            str(e),
        ) from e

    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    try:
        # The name is unused: the tar members already carry the picked
        # folder as their first path segment.
        await workspace_service.install_skill(
            workspace,
            workspace_service.tar_stream(parsed, files),
            "tar",
            "skill",
            agent_id=agent_id,
        )
    except (SkillUploadError, ValueError) as e:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            str(e),
        ) from e


@workspace_router.post(
    "/skill/from-library",
    status_code=status.HTTP_201_CREATED,
)
async def add_skills_from_library(
    body: AddSkillsFromLibraryRequest,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    storage: StorageBase = Depends(get_storage),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
    skill_hubs: dict[str, SkillHubBase] = Depends(get_skill_hubs),
) -> AddFromLibraryResponse:
    """Put skills the user has already installed into this workspace.

    Each one is re-downloaded from its hub and piped into the
    workspace; the server holds no copy in between. Adding is
    per-skill, and the response says which ones landed.
    """
    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )

    added: list[str] = []
    failed: dict[str, str] = {}
    for skill_id in body.skill_ids:
        record = await storage.get_skill(user_id, skill_id)
        if record is None:
            failed[skill_id] = "Not in your library."
            continue
        hub = skill_hubs.get(record.hub_id or "")
        if hub is None:
            failed[
                record.name
            ] = f"Its hub {record.hub_id!r} is no longer registered."
            continue
        try:
            archive = await hub.download(
                user_id,
                record.card_id or record.name,
                record.version,
            )
            await workspace_service.install_skill(
                workspace,
                archive.stream,
                archive.format,
                record.name,
                agent_id=agent_id,
            )
        except Exception as e:  # pylint: disable=broad-except
            failed[record.name] = _describe_exception(e)
            continue
        added.append(record.name)

    return AddFromLibraryResponse(added=added, failed=failed)


@workspace_router.delete(
    "/skill/{skill_name}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def remove_skill(
    skill_name: str,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> None:
    """Remove a skill from the session's workspace by name."""
    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    try:
        await workspace.remove_skill(skill_name, agent_id=agent_id)
    except (KeyError, AgentPurgedError):
        # A missing skill or an already purged partition needs no removal.
        return


# ---------------------------------------------------------------------------
# File browsing endpoints
# ---------------------------------------------------------------------------


@workspace_router.get("/directories")
async def list_workspace_directory(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(
        default="",
        description=(
            "Absolute path, or one relative to the workspace root. "
            "Empty lists the workspace root itself."
        ),
    ),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> DirectoryListing:
    """List one directory level, reachable from a session's workspace.

    Paths are not confined to the workspace root: for a sandboxed
    backend the reachable filesystem is the sandbox, and for a local
    one the caller is already trusted with the host.

    The resolved absolute path comes back alongside the entries, so a
    caller browsing with relative paths can still show where it is.
    """
    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    backend = workspace.get_backend()
    target = backend.abspath(path, cwd=workspace.workdir)

    entry = await backend.stat(target)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Directory not found.",
        )
    if not entry.is_dir:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Requested path is a file, not a directory.",
        )

    # One call for the whole directory: asking per entry would be one
    # round trip each on a sandboxed backend, times three attributes.
    return DirectoryListing(
        path=target,
        entries=[
            DirectoryEntry(
                name=entry.name,
                is_dir=entry.is_dir,
                size_bytes=entry.size_bytes,
                updated_at=entry.mtime,
            )
            for entry in await backend.scandir(target)
        ],
    )


@workspace_router.get("/status")
async def get_workspace_status(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> WorkspaceStatus:
    """Report where a session is pointed, and the git state of that place.

    The directory comes from the session's own ``cwd`` rather than a
    query parameter: it is the session's anchor, and resolving a
    relative one needs the workspace root the client cannot see.

    Git is best-effort. A directory that is not a repository is the
    normal case, not an error, and the sandboxed backends differ in how
    they report a missing binary or an unreachable container — so every
    failure collapses to ``git: null`` and the rest of the response is
    still served.
    """
    return await workspace_service.read_status(
        user_id,
        agent_id,
        session_id,
    )


def _workspace_token_scope(
    agent_id: str,
    session_id: str,
    path: str,
) -> str:
    """Return the capability scope for one workspace file download.

    Binds ``agent_id``, ``session_id``, and ``path`` under a dedicated
    ``workspace/`` namespace so a token minted for one session cannot be
    replayed against another session or against other capability endpoints
    sharing ``download_secret``.
    """
    encoded_agent = quote(agent_id, safe="")
    encoded_session = quote(session_id, safe="")
    encoded_path = quote(path, safe="")
    return f"workspace/{encoded_agent}/{encoded_session}/{encoded_path}"


@workspace_router.post("/files/download-token")
async def create_download_token(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(..., description="The path the token will authorize."),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> DownloadTokenResponse:
    """Mint a short-lived token for a browser-native download.

    The browser writes the response straight to disk only when it
    issues the request itself, and such a request carries no custom
    header — hence a credential in the URL. Fetching with ``X-User-ID``
    instead works but holds the whole file in the tab.

    Minting depends on the normal identity, so whatever replaces
    ``X-User-ID`` guards this too.

    The session is resolved here only to fail early: the download is a
    browser navigation, so an error there surfaces as a raw error page
    rather than something the UI can show.
    """
    await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    # Signed verbatim, not resolved: the download verifies against the
    # query string it receives, and resolving needs a user the token
    # has not been read yet to supply.
    token, expires_at = workspace_service.sign_download_token(
        user_id,
        _workspace_token_scope(agent_id, session_id, path),
    )
    return DownloadTokenResponse(token=token, expires_at=expires_at)


@workspace_router.get("/files")
async def read_workspace_file(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(
        ...,
        description="Absolute path, or one relative to the workspace root.",
    ),
    download: bool = Query(
        default=False,
        description="Force a Content-Disposition attachment.",
    ),
    token: str
    | None = Query(
        default=None,
        description=(
            "A token from ``POST /workspace/files/download-token``, "
            "accepted in place of the ``X-User-ID`` header so a browser "
            "navigation can download the file directly."
        ),
    ),
    x_user_id: str | None = Header(default=None),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> StreamingResponse:
    """Stream one file out of a session's workspace.

    The body is piped chunk by chunk rather than read whole: the API
    process is shared, so one large download must not be able to
    exhaust it for everyone else.
    """
    if token is not None:
        try:
            user_id = workspace_service.verify_download_token(
                token,
                _workspace_token_scope(agent_id, session_id, path),
            )
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(e),
            ) from e
    elif x_user_id:
        user_id = x_user_id
    else:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-User-ID header or download token is required.",
        )

    workspace = await workspace_service.resolve(
        user_id,
        agent_id,
        session_id,
    )
    backend = workspace.get_backend()
    target = backend.abspath(path, cwd=workspace.workdir)
    basename = backend.basename(target) or "download"

    entry = await backend.stat(target)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="File not found.",
        )
    if entry.is_dir:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Requested path is a directory, not a file.",
        )

    media_type = (
        mimetypes.guess_type(basename)[0] or "application/octet-stream"
    )

    headers: dict[str, str] = {}
    # Lets the browser show real download progress instead of a
    # spinner of unknown length; omitted when the backend cannot stat.
    if entry.size_bytes is not None:
        headers["Content-Length"] = str(entry.size_bytes)
    # Only the preview whitelist may render inline; a scriptable type
    # (text/html, image/svg+xml, ...) is forced to a download so a crafted
    # file cannot run in the app origin.
    if download or media_type not in WORKSPACE_INLINE_MEDIA_TYPES:
        headers[
            "Content-Disposition"
        ] = f"attachment; filename*=UTF-8''{quote(basename)}"
    # The declared type is authoritative — never let the browser sniff a
    # scriptable type out of the bytes.
    headers["X-Content-Type-Options"] = "nosniff"

    return StreamingResponse(
        backend.read_stream(target),
        media_type=media_type,
        headers=headers,
    )


@workspace_router.get("/files/edit-access")
async def get_file_edit_access(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> FileEditAccess:
    """Report path-scope eligibility; reading and saving recheck it."""
    return await workspace_service.file_edit_access(
        user_id,
        agent_id,
        session_id,
        path,
    )


@workspace_router.get("/files/text")
async def read_workspace_text(
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> TextFileSnapshot:
    """Return an allowed editor snapshot with a content revision.

    Files outside the workspace and persisted session cwd remain available
    through the read-only endpoint, but cannot be opened for editing.
    """
    return await workspace_service.read_text_file(
        user_id,
        agent_id,
        session_id,
        path,
    )


@workspace_router.put("/files/text")
async def save_workspace_text(
    body: TextFileSaveRequest,
    agent_id: str = Query(...),
    session_id: str = Query(...),
    path: str = Query(...),
    user_id: str = Depends(get_current_user_id),
    workspace_service: WorkspaceService = Depends(get_workspace_service),
) -> TextFileSnapshot:
    """Save an existing file within the workspace or persisted session cwd.

    Selecting cwd grants editing within that directory.
    X-User-ID is a temporary identity mechanism, not authentication.
    This API still requires a trusted deployment. Revision checking is
    optimistic and cannot exclude Agent or external-process writes.
    """
    return await workspace_service.save_text_file(
        user_id,
        agent_id,
        session_id,
        path,
        body,
    )
