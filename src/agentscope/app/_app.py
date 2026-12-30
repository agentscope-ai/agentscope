# -*- coding: utf-8 -*-
"""AgentScope app factory."""
import json
import os
import secrets
from weakref import WeakValueDictionary
from typing import Type, TYPE_CHECKING, Any

from pydantic import TypeAdapter

from ._lifespan import lifespan
from ._oauth import OAuthBoundary, OpenAIOAuthConfig
from ._service._oauth import OAuthService
from .access import DenyAllResourceAccessPolicy, ResourceAccessPolicyBase
from .hub import HubBase, HubError, MCPHubBase, SkillHubBase
from ._service._session import SessionBusyError
from .rag.blob_store import BlobStoreBase, LocalBlobStore
from .rag.knowledge_base_manager import KnowledgeBaseManagerBase
from .workspace_manager import WorkspaceManagerBase
from ..workspace import AgentPurgedError
from ._router import (
    asr_router,
    agent_router,
    background_task_router,
    channel_router,
    chat_router,
    credential_router,
    health_router,
    hub_router,
    knowledge_base_router,
    embedding_model_router,
    mcp_router,
    model_router,
    realtime_router,
    tts_model_router,
    voice_profile_router,
    schedule_router,
    session_router,
    skill_router,
    sop_router,
    workspace_router,
)
from ._types import (
    AgentMiddlewareFactory,
    AgentToolFactory,
    RealtimeIceServer,
    SubAgentTemplate,
)
from .channel import ChannelBase, ChannelTypeRegistry
from .message_bus import MessageBus
from .storage import StorageBase
from ..agent import Agent
from ..credential import CredentialFactory, CredentialBase
from ..rag import ChunkerBase, ParserBase, TextParser
from ..rag._chunker import BUILTIN_CHUNKERS

from .._logging import logger
from .._version import __version__


if TYPE_CHECKING:
    from fastapi import FastAPI
    from fastapi.middleware import Middleware as FastAPIMiddleware
else:
    FastAPI = Any
    FastAPIMiddleware = Any


def _index_hubs(hubs: list | None, kind: str) -> dict:
    """Key the hubs by id, rejecting duplicates.

    Args:
        hubs (`list | None`):
            The hubs passed to :func:`create_app`.
        kind (`str`):
            The hub kind, used in the error message.

    Returns:
        `dict`:
            The hubs keyed by :attr:`HubBase.hub_id`.

    Raises:
        `ValueError`:
            When two hubs of the same kind share an id, which would make
            them indistinguishable in the routes.
    """
    indexed: dict[str, HubBase] = {}
    for hub in hubs or []:
        if hub.hub_id in indexed:
            raise ValueError(
                f"Duplicate {kind} hub id {hub.hub_id!r}: hub ids must be "
                f"unique so routes address exactly one hub.",
            )
        indexed[hub.hub_id] = hub
    return indexed


def _load_realtime_ice_servers(
    configured: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Load and validate browser-compatible ICE server dictionaries."""
    servers: Any = configured
    if servers is None:
        raw = os.getenv("AGENTSCOPE_REALTIME_ICE_SERVERS", "")
        if not raw.strip():
            return []
        try:
            servers = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(
                "AGENTSCOPE_REALTIME_ICE_SERVERS must be valid JSON.",
            ) from exc

    validated = TypeAdapter(list[RealtimeIceServer]).validate_python(servers)
    return [
        server.model_dump(mode="json", by_alias=True, exclude_none=True)
        for server in validated
    ]


def create_app(
    storage: StorageBase,
    message_bus: MessageBus,
    workspace_manager: WorkspaceManagerBase,
    knowledge_base_manager: KnowledgeBaseManagerBase | None = None,
    knowledge_parsers: list[ParserBase] | dict[str, ParserBase] | None = None,
    knowledge_chunkers: list[Type[ChunkerBase]] | None = None,
    blob_store: BlobStoreBase | None = None,
    enable_index_worker: bool = True,
    mcp_hubs: list[MCPHubBase] | None = None,
    skill_hubs: list[SkillHubBase] | None = None,
    *,
    enable_chunker_updates: bool = False,
    enable_channel_worker: bool = True,
    enable_scheduler: bool = True,
    openai_oauth: OpenAIOAuthConfig | None = None,
    extra_credentials: list[Type[CredentialBase]] | None = None,
    extra_middlewares: list[FastAPIMiddleware] | None = None,
    extra_agent_middlewares: AgentMiddlewareFactory | None = None,
    extra_agent_tools: AgentToolFactory | None = None,
    tool_offload_timeout_secs: float | None = 10.0,
    tool_offload_timeouts: dict[str, float | None] | None = None,
    custom_subagent_templates: list[SubAgentTemplate] | None = None,
    custom_agent_cls: Type[Agent] | None = None,
    resource_access_policy: ResourceAccessPolicyBase | None = None,
    channels: list[Type[ChannelBase]] | None = None,
    download_secret: str | None = None,
    realtime_ice_servers: list[dict[str, Any]] | None = None,
    allowed_stdio_commands: list[str] | None = None,
    title: str = "AgentScope",
    version: str = __version__,
    **kwargs: Any,
) -> FastAPI:
    """Create and configure a FastAPI application.

    This is the primary entry point for embedding AgentScope into an existing
    service or running it standalone.  All built-in routers are registered
    automatically; pass ``extra_middlewares`` to add your own.

    Usage — standalone::

        app = create_app(
            storage=RedisStorage(),
            message_bus=RedisMessageBus(),
            workspace_manager=LocalWorkspaceManager(),
        )
        uvicorn.run(app, host="0.0.0.0", port=8000)

    Usage — mount onto an existing app::

        root = FastAPI()
        agentscope_app = create_app(
            storage=RedisStorage(),
            message_bus=RedisMessageBus(),
            workspace_manager=LocalWorkspaceManager(),
        )
        root.mount("/agentscope", agentscope_app)

    Args:
        storage (`StorageBase`):
            The storage backend.  Its lifecycle (``__aenter__`` /
            ``__aexit__``) is managed by the app lifespan.
        message_bus (`MessageBus`):
            The live message bus used for cross-session inbox delivery
            and idle-session triggers. Required — the bus is intentionally
            decoupled from ``storage`` so the persistence backend (e.g.
            SQL) can differ from the transport backend (Redis). Its
            lifecycle is also managed by the app lifespan.
        workspace_manager (`WorkspaceManagerBase`):
            The workspace manager. Required — every chat run and every
            ``/workspace`` endpoint depends on it. Its lifecycle (
            ``__aenter__`` / ``__aexit__``) is managed by the app
            lifespan. Pass a :class:`~agentscope.app._manager.
            LocalWorkspaceManager` for local-directory workspaces.
        knowledge_base_manager (`KnowledgeBaseManagerBase | None`, \
         optional):
            The knowledge base manager that owns knowledge base
            lifecycle and serves
            :class:`~agentscope.rag.KnowledgeBase`
            runtime handles to both HTTP service and agent code.
            The manager carries its own vector store instance — its
            ``__aenter__`` / ``__aexit__`` enter and release that
            vector store, so the caller does not pass the vector
            store separately.  ``None`` disables knowledge base
            endpoints entirely.
        knowledge_parsers (`list[ParserBase] | dict[str, ParserBase] | \
         None`, optional):
            Parsers registered for knowledge base document uploads.
            Pass a **list** to have the service route by each parser's
            ``supported_media_types`` (later entries override earlier
            ones for overlapping types, with a warning); pass a
            **dict** ``media_type → parser`` for explicit routing
            (one parser bound to multiple types, type aliases, ...).
            Use lowercase keys. The worker lowercases the upload's
            Content-Type before lookup but keeps dict keys unchanged.
            Defaults to ``[TextParser()]`` when
            ``knowledge_base_manager`` is set.

            To accept only XLSM workbooks, including uploads labeled
            ``application/vnd.ms-excel.sheet.macroEnabled.12``, use:

            .. code-block:: python

                from agentscope.rag import ExcelParser

                xlsm = "application/vnd.ms-excel.sheet.macroenabled.12"
                knowledge_parsers = {xlsm: ExcelParser()}

        knowledge_chunkers (`list[Type[ChunkerBase]] | None`, optional):
            The chunker classes users can choose from when creating a
            knowledge base. The selected type and parameters are stored
            on the knowledge base record, may be updated with a full
            reindex, and are reconstructed by the index worker. Defaults
            to the built-in chunkers when
            ``knowledge_base_manager`` is set.
        blob_store (`BlobStoreBase | None`, optional):
            Backend storing uploaded document bytes between the
            upload endpoint and the indexing worker.  Required when
            ``knowledge_base_manager`` is set; defaults to
            :class:`~agentscope.app.rag.blob_store.LocalBlobStore`
            rooted at ``./blobs``.  Its lifecycle (``__aenter__`` /
            ``__aexit__``) is managed by the app lifespan.
        enable_chunker_updates (`bool`, defaults to ``False``):
            Allow changing an existing knowledge base's chunker. Enable
            after its indexing workers, read and write traffic, and chat
            retrieval have moved to upgraded instances. Once a chunker has
            changed, all instances must continue to support reindexing,
            even if further edits are disabled.
        enable_index_worker (`bool`, defaults to ``True``):
            When ``True`` (embedded deployment) the API process starts
            an :class:`~agentscope.app._service.IndexWorker` and an
            :class:`~agentscope.app._service.IndexSweeper` in its
            lifespan, and dispatches indexing tasks via an
            in-process queue.  When ``False`` (dedicated deployment)
            the API process performs no indexing — a separate worker
            process is expected to consume tasks from the message
            bus.  No effect when ``knowledge_base_manager`` is
            ``None``.
        mcp_hubs (`list[MCPHubBase] | None`, optional):
            The MCP hubs that provide MCPs.
        skill_hubs (`list[SkillHubBase] | None`, optional):
            The SkillHubs that provide skills.
        enable_channel_worker (`bool`, defaults to ``True``):
            Whether this process holds the channels' long connections.
            ``True`` (embedded deployment) suits a desktop build or a
            single API process. Set ``False`` when running dedicated
            channel workers: a platform gives one bot's events to one
            connection, so every replica connecting would either waste
            connections or duplicate messages. The channel API, the
            client factory and webhook delivery stay available either
            way — only the connections move.
        enable_scheduler (`bool`, defaults to ``True``):
            Whether this process owns the schedule timers. APScheduler's
            jobstore is in-memory, so every process holding them fires
            every cron tick and a schedule runs once per replica — set
            ``False`` on all but one. The schedule API and the agent's
            schedule tools stay available either way; those processes
            persist the record and notify the owner over the bus.
        openai_oauth (OpenAIOAuthConfig | None):
            Opt-in model sign-in. Local profiles may share one trusted
            desktop. Gateway mode requires a fixed authenticated owner.
        extra_credentials (`list[Type[CredentialBase]] | None`, optional):
            Additional :class:`~agentscope.credential.CredentialBase`
            subclasses to register before the app starts.  Equivalent to
            calling :func:`~agentscope.credential.CredentialFactory.
            register_credential` for each class.
        allowed_stdio_commands (`list[str] | None`, optional):
            Executables that callers may add to a workspace as stdio
            MCPs. A stdio server runs a local process, so unrestricted
            registration can execute code as the service's OS user.
            Commands match exactly, including any path. When an
            allowlist is configured, dangerous loader/path environment
            overrides (such as ``PATH``, ``LD_PRELOAD``, ``NODE_OPTIONS``,
            and ``PYTHONPATH``) are also rejected. Direct registration
            rejects a disallowed command or environment variable with
            HTTP 403.
            Adding from the library, including from an installed hub
            card, reports each rejected entry in ``failed``.
            ``None`` (the default) allows any command. An empty list
            blocks all new stdio additions through these two routes.
            Existing workspace entries and ``default_mcps`` are outside
            the scope of this check.
        extra_middlewares (`list[Middleware] | None`, optional):
            Additional ASGI middlewares to add to the application.
        extra_agent_middlewares (`AgentMiddlewareFactory | None`, optional):
            An async factory ``(user_id, agent_id, session_id, workspace) ->
            awaitable of list[MiddlewareBase]`` that produces extra
            :class:`~agentscope.middleware.MiddlewareBase` instances to
            attach to the agent on each invocation.  Called once per agent
            assembly (i.e. per chat turn / scheduled trigger), so it can
            return user/session-specific middleware (auth, audit logging,
            tenant isolation, etc.).  ``workspace`` is the session's
            resolved :class:`~agentscope.workspace.WorkspaceBase`, exposing
            ``workdir`` and ``get_backend()`` for filesystem-backed
            middleware such as
            :class:`~agentscope.middleware.AgenticMemoryMiddleware`.
            Factories written against the older three-argument signature
            keep working — the fourth argument is only passed to factories
            that accept it.  The returned middlewares are appended to the
            framework-supplied ones (e.g. ``ToolOffloadMiddleware``).
        extra_agent_tools (`AgentToolFactory | None`, optional):
            An async factory ``(user_id, agent_id, session_id) -> awaitable
            of list[ToolBase]`` that produces extra
            :class:`~agentscope.tool.ToolBase` instances to register in the
            agent's toolkit on each invocation.  Useful when tool
            availability depends on the caller (per-tenant integrations,
            user-specific credentials).  The returned tools are added to
            the workspace-derived tools in the toolkit's ``"basic"`` group.
            For a bound method whose instance cannot be weakly referenced,
            return the same :class:`~agentscope.tool.FunctionTool` instance
            when resuming a pending approval. Rewrapping the method will
            prompt the user again.
        tool_offload_timeout_secs (`float | None`, defaults to ``10.0``):
            Seconds to wait before moving a tool call to the background.
            Set to ``None`` to disable offloading for all tools, including
            those with individual timeouts.
        tool_offload_timeouts (`dict[str, float | None] | None`, optional):
            Override the wait in seconds by tool name. For example,
            ``{"Bash": 60.0, "Submit": None}`` waits up to a minute for
            Bash and always waits for Submit. Tools that forbid background
            execution always stay in the foreground.
        custom_subagent_templates (`list[SubAgentTemplate] | None`, optional):
            Reusable blueprints for sub-agent creation within teams.
            Each template defines a sub-agent *type* (e.g. ``"researcher"``,
            ``"coder"``) with pre-configured system prompt, context config,
            ReAct config, permission context, and task context. When
            registered, the ``AgentCreate`` tool exposes a
            ``subagent_type`` parameter so the leader agent can route to
            the appropriate template.  See
            :class:`~agentscope.app._types.SubAgentTemplate` for details.
        custom_agent_cls (`Type[Agent] | None`, optional):
            A custom :class:`~agentscope.agent.Agent` subclass to use
            when assembling agents.  When ``None`` (default), the
            built-in :class:`~agentscope.agent.Agent` is used.
        resource_access_policy (`ResourceAccessPolicyBase | None`, optional):
            Policy deciding whether a viewer may access
            credentials / agents / knowledge bases owned by another
            user. When ``None`` (default), a
            :class:`DenyAllResourceAccessPolicy` is installed which
            preserves the historical owner-isolated behavior.
        channels (`list[Type[ChannelBase]] | None`, optional):
            Channel adapter classes this service allows (e.g.
            ``[DingTalkChannel, FeishuChannel, DiscordChannel]``).  Each class
            self-describes its ``channel_type``, credentials and config,
            so the service registers it without a separate table; pass a
            custom :class:`~agentscope.app.channel.ChannelBase` subclass
            to add a platform.  When ``None`` (default), no channel types
            are registered and the channel feature stays off until the
            caller opts in by passing at least one adapter class.
        download_secret (`str | None`, optional):
            Signs the short-lived tokens that let a browser download a
            workspace file by navigation. Defaults to a value generated
            per process, which is fine for a single instance but **must
            be set explicitly behind a load balancer** — otherwise a
            token minted by one replica is rejected by the next, and
            downloads fail at random.
        realtime_ice_servers (`list[dict[str, Any]] | None`, optional):
            STUN and TURN servers exposed to browser WebRTC clients. When
            omitted, the JSON array in
            ``AGENTSCOPE_REALTIME_ICE_SERVERS`` is used. The default is an
            empty list, which permits host candidates without silently
            sending network metadata to a public STUN service.
        title (`str`, defaults to ``"AgentScope"``):
            OpenAPI title shown in the docs UI.
        version (`str`, defaults to the package version):
            API version shown in the docs UI.

    Returns:
        `FastAPI`: A fully configured application ready to serve requests.
    """
    from fastapi import FastAPI, Request, status
    from fastapi.responses import JSONResponse

    # Register any user-supplied credential types before the app starts
    for cls in extra_credentials or []:
        CredentialFactory.register_credential(cls)

    app = FastAPI(title=title, version=version, lifespan=lifespan)

    # Attach shared state that lifespan and dependencies read from app.state
    app.state.storage = storage
    app.state.message_bus = message_bus
    workspace_manager.bind_storage(storage)
    app.state.workspace_manager = workspace_manager
    app.state.knowledge_base_manager = knowledge_base_manager
    app.state.oauth = (
        OAuthService(openai_oauth, storage) if openai_oauth else None
    )
    app.state.extra_agent_middlewares = extra_agent_middlewares
    app.state.extra_agent_tools = extra_agent_tools
    app.state.tool_offload_timeout_secs = tool_offload_timeout_secs
    app.state.tool_offload_timeouts = tool_offload_timeouts
    app.state.custom_agent_cls = custom_agent_cls
    app.state.resource_access_policy = (
        resource_access_policy or DenyAllResourceAccessPolicy()
    )
    # Channel types this service allows. A channel class self-describes
    # its credentials / config, so the registry is built straight from
    # the list — it has no lifecycle, so it lives on app.state directly
    # rather than being created in the lifespan. Empty by default: the
    # channel feature is off until the caller passes at least one class.
    app.state.channel_type_registry = ChannelTypeRegistry(channels or [])
    app.state.mcp_hubs = _index_hubs(mcp_hubs, "MCP")
    app.state.skill_hubs = _index_hubs(skill_hubs, "skill")
    app.state.allowed_stdio_commands = (
        None
        if allowed_stdio_commands is None
        else frozenset(allowed_stdio_commands)
    )
    app.state.download_secret = download_secret or secrets.token_urlsafe(32)
    app.state.realtime_ice_servers = _load_realtime_ice_servers(
        realtime_ice_servers,
    )
    app.state.realtime_connections = {}
    app.state.realtime_offer_locks = WeakValueDictionary()

    # Parser / chunker / blob-store defaults only make sense when the
    # KB feature is actually enabled.  When ``knowledge_base_manager`` is
    # ``None`` every KB endpoint is disabled, so leaving these as ``None``
    # avoids unused imports being eagerly constructed at app startup.
    unknown_kwargs = set(kwargs) - {"knowledge_chunker"}
    if unknown_kwargs:
        logger.warning(
            "Ignoring unknown create_app() arguments: %s",
            sorted(unknown_kwargs),
        )

    if knowledge_base_manager is not None:
        app.state.knowledge_parsers = (
            knowledge_parsers
            if knowledge_parsers is not None
            else [TextParser()]
        )
        chunker_classes = list(
            knowledge_chunkers
            if knowledge_chunkers is not None
            else BUILTIN_CHUNKERS,
        )
        # Backward compatibility: the deprecated ``knowledge_chunker``
        # instance is only used for its class.
        if "knowledge_chunker" in kwargs:
            logger.warning(
                "The `knowledge_chunker` argument of create_app() is "
                "deprecated, use `knowledge_chunkers` instead.",
            )
            legacy_cls = type(kwargs["knowledge_chunker"])
            if legacy_cls not in chunker_classes:
                chunker_classes.append(legacy_cls)
        seen_chunker_types: dict[str, Type[ChunkerBase]] = {}
        for cls in chunker_classes:
            if cls.chunker_type in seen_chunker_types:
                raise ValueError(
                    f"Duplicate chunker_type {cls.chunker_type!r}: "
                    f"{seen_chunker_types[cls.chunker_type].__name__} and "
                    f"{cls.__name__}.",
                )
            seen_chunker_types[cls.chunker_type] = cls
        app.state.knowledge_chunkers = chunker_classes
        app.state.blob_store = (
            blob_store
            if blob_store is not None
            else LocalBlobStore(root_dir="./blobs")
        )
    else:
        app.state.knowledge_parsers = knowledge_parsers
        app.state.knowledge_chunkers = knowledge_chunkers
        app.state.blob_store = blob_store
    app.state.enable_chunker_updates = enable_chunker_updates
    app.state.enable_index_worker = (
        enable_index_worker and knowledge_base_manager is not None
    )
    app.state.enable_channel_worker = enable_channel_worker
    app.state.enable_scheduler = enable_scheduler

    # Validate custom sub-agent templates for duplicate types and store in
    #  app.state
    templates = custom_subagent_templates or []
    seen_types: set[str] = set()
    duplicates: set[str] = set()
    for t in templates:
        if t.type in seen_types:
            duplicates.add(t.type)
        seen_types.add(t.type)
    if duplicates:
        raise ValueError(
            f"Duplicate sub_agent_template type(s): {duplicates}",
        )
    app.state.custom_subagent_templates = {t.type: t for t in templates}

    # Built-in routers
    for router in (
        asr_router,
        agent_router,
        background_task_router,
        chat_router,
        credential_router,
        health_router,
        hub_router,
        knowledge_base_router,
        mcp_router,
        schedule_router,
        session_router,
        skill_router,
        sop_router,
        workspace_router,
        model_router,
        realtime_router,
        tts_model_router,
        voice_profile_router,
        embedding_model_router,
        channel_router,
    ):
        app.include_router(router)

    @app.exception_handler(SessionBusyError)
    async def _on_session_busy(
        _: Request,
        exc: SessionBusyError,
    ) -> JSONResponse:
        """Allow callers to retry deletion after lock contention."""
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": str(exc)},
        )

    @app.exception_handler(AgentPurgedError)
    async def _on_agent_purged(
        _: Request,
        exc: AgentPurgedError,
    ) -> JSONResponse:
        """A skill write that lost the race with agent deletion."""
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @app.exception_handler(HubError)
    async def _on_hub_error(_: Request, exc: HubError) -> JSONResponse:
        """Report an upstream registry failure as a gateway error.

        A hub is a third party we proxy, so its 429 or 500 is not this
        service's fault and must not read as one — a 500 here would send
        the user hunting for a bug on our side.
        """
        status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if exc.status_code == 429
            else status.HTTP_502_BAD_GATEWAY
        )
        return JSONResponse(
            status_code=status_code,
            content={"detail": str(exc)},
        )

    # Optional extra middlewares
    for middleware in extra_middlewares or []:
        app.add_middleware(middleware.cls, **middleware.kwargs)
    if openai_oauth:
        app.add_middleware(OAuthBoundary, config=openai_oauth)

    return app
