# -*- coding: utf-8 -*-
"""Toolkit assembly for an (agent, session) pair.

The single entry point :func:`get_toolkit` gathers every tool source —
workspace builtins, MCPs, skills, planning tools (Task*), background-task
control (ToolStop), schedule control (Schedule*), team participation
tools, and caller-supplied extras — into one :class:`Toolkit`.
"""
from typing import Any, Literal

from ..._version import __version__
from ..._utils._common import fingerprint
from ..channel import ChannelBase, FeishuChannel, DingTalkChannel
from .._manager import BackgroundTaskManager, SchedulerManager
from .._client_external_tool import (
    ClientBuiltinToolName,
    ClientExternalTool,
    ClientExternalToolDefinition,
)
from ..message_bus import MessageBus
from .._tool import (
    SubmitHandover,
    SubmitVerdict,
    AgentCreate,
    AgentInvite,
    TeamCreate,
    TeamDelete,
    TeamSay,
)
from .._types import AgentToolFactory, SubAgentTemplate
from ..storage import AgentRecord, SessionRecord, StorageBase
from ..workspace_manager import WorkspaceManagerBase
from ...middleware import MiddlewareBase
from ...tool import (
    AskUser,
    TaskCreate,
    TaskGet,
    TaskList,
    TaskUpdate,
    ToolBase,
    Toolkit,
    ToolGroup,
)
from ...workspace import LocalWorkspace, WorkspaceBase
from ..access import ResourceKind
from ._access import ResourceAccessService


def _bind_builtins(
    tools: list[ToolBase],
    *resources: object,
) -> list[ToolBase]:
    """Version tools at their trusted factory, before extensions are added."""
    # Bump for incompatible built-in implementation or policy changes
    # within a release.
    version = fingerprint([__version__, 1, resources])
    for tool in tools:
        tool.approval_version = version
    return tools


async def get_channel_tools(
    channel: ChannelBase,
    workspace: WorkspaceBase,
    channel_user_id: str | None,
) -> list[ToolBase]:
    """Bind built-in channel tools to the account and effective caller."""
    tools = await channel.list_tools(workspace, channel_user_id)
    if (
        tools
        and type(channel) in (FeishuChannel, DingTalkChannel)
        and channel.tool_config_revision is not None
    ):
        _bind_builtins(
            tools,
            channel.channel_id,
            channel.tool_config_revision,
            channel_user_id,
            workspace.workspace_id,
            workspace.get_backend().approval_resource_id,
        )
    return tools


async def get_toolkit(
    *,
    storage: StorageBase,
    workspace: WorkspaceBase,
    workspace_manager: WorkspaceManagerBase,
    scheduler_manager: SchedulerManager,
    background_task_manager: BackgroundTaskManager,
    message_bus: MessageBus,
    middlewares: list[MiddlewareBase],
    user_id: str,
    agent_record: AgentRecord,
    session_record: SessionRecord,
    resource_access_service: ResourceAccessService,
    extra_factory: AgentToolFactory | None = None,
    sub_agent_templates: dict[str, SubAgentTemplate] | None = None,
    team_role: Literal["leader", "worker"] | None = None,
    channel_tools: list[ToolBase] | None = None,
    client_external_tools: list[ClientExternalToolDefinition] | None = None,
    sop_dispatch: str | None = None,
    client_builtin_tools: list[ClientBuiltinToolName] | None = None,
) -> Toolkit:
    """Assemble the complete :class:`Toolkit` for one chat turn.

    Tool sources (in attachment order):

    1. Workspace builtins (Bash / Read / Write / Grep / …)
    2. Planning tools (:class:`TaskCreate` / :class:`TaskList` /
       :class:`TaskGet` / :class:`TaskUpdate`)
    3. Background-task control (:class:`ToolStop`, from
       :meth:`BackgroundTaskManager.list_tools`)
    4. Schedule control (:class:`ScheduleCreate` / :class:`ScheduleView`
       / :class:`ScheduleDelete` / :class:`ScheduleList`, from
       :meth:`SchedulerManager.list_tools`). Only attached when the
       session has a model configured (Schedule tools need a model to
       fire new chats with).
    5. Team tools — by caller-resolved ``team_role``: a worker gets only
       ``TeamSay``; anyone else gets the full leader-side toolset.
    6. Caller-supplied extras (``extra_factory``)
    7. Channel platform tools — the caller resolves them (once, shared
       with the system-prompt attachment) and passes ``channel_tools``.
    8. Client external tools declared for this chat run.

    Plus the workspace's skills and MCPs, which become the toolkit's
    ``skills_or_loaders`` and ``mcps`` parameters.

    Args:
        storage (`StorageBase`):
            Application storage backend; needed by team tools to read
            fresh team / session state at call time, and by schedule
            tools.
        workspace (`WorkspaceBase`):
            Pre-resolved per-session workspace (caller resolves it
            via :meth:`WorkspaceManagerBase.get_workspace`). Used here
            for tool / skill / MCP discovery.
        workspace_manager (`WorkspaceManagerBase`):
            Workspace manager passed to team tools so they can resolve
            session workspaces during cross-agent operations.
        scheduler_manager (`SchedulerManager`):
            Application scheduler. Provides the four schedule tools and
            persists schedules through it.
        background_task_manager (`BackgroundTaskManager`):
            Application background-task registry. Provides the
            :class:`ToolStop` tool bound to its live task dict.
        message_bus (`MessageBus`):
            Application message bus; passed to team tools so they can
            push HintBlocks + wakeups when delivering inter-session
            messages.
        middlewares (`list[MiddlewareBase]`):
            The agent middlewares that may provide tools to the agent via the
            `list_tools` interface.
        user_id (`str`):
            Caller user id.
        agent_record (`AgentRecord`):
            Pre-loaded agent record (loaded once by the caller). Still
            used for its identity (``id``) and for pipeline consumers
            downstream; the ``source`` field is no longer the team-tool
            gate — see ``team_role`` below.
        session_record (`SessionRecord`):
            Pre-loaded session record (loaded once by the caller).
            Used for the schedule-tool model configuration.
        resource_access_service (`ResourceAccessService`):
            Resource access service used to list agents visible to the
            caller when constructing the optional ``AgentInvite`` tool.
        extra_factory (`AgentToolFactory | None`, optional):
            Async factory invoked once per assembly to produce
            user/session-specific extra tools.
        sub_agent_templates (`dict[str, SubAgentTemplate] | None`, \
optional):
            Sub-agent template registry, keyed by template type.
            Passed to the ``AgentCreate`` tool so it can route to
            the appropriate template when a ``subagent_type`` is
            specified by the leader agent.
        team_role (`Literal["leader", "worker"] | None`, optional):
            The session's team role, resolved once by the caller.
            ``None`` means not in any team.
        sop_dispatch (`str | None`, optional):
            ``"<run id>:<step index>"`` when this turn is a SOP
            step's, which gives it a submit tool.
        channel_tools (`list[ToolBase] | None`, optional):
            Platform tools of the originating channel, resolved once
            by the caller. ``None`` / empty when channel-less.
        client_external_tools (`list[ClientExternalToolDefinition] | None`, \
optional):
            Validated external tools supported by the active client for this
            run. They are not persisted in the session.
        client_builtin_tools (`list[ClientBuiltinToolName] | None`):
            Native external tools enabled by the active client for this run.
            Unattended callers leave this empty.

    Returns:
        `Toolkit`: Fully populated toolkit (tools + skills + MCPs).
    """

    tool_groups = []
    scope = (
        user_id,
        agent_record.id,
        session_record.id,
        session_record.config.workspace_id,
        session_record.config.cwd,
    )

    # The general tools running in the workspace
    tools = await workspace.list_tools()
    if getattr(workspace.list_tools, "__func__", None) in (
        WorkspaceBase.list_tools,
        LocalWorkspace.list_tools,
    ):
        _bind_builtins(
            tools,
            scope,
            type(workspace).__module__,
            type(workspace).__qualname__,
            workspace.workspace_id,
            workspace.workdir,
            workspace.get_backend().approval_resource_id,
        )

    # Planning tools — always on.
    tools += _bind_builtins(
        [TaskCreate(), TaskList(), TaskGet(), TaskUpdate()],
        scope,
    )

    # Background-task control.
    background = await background_task_manager.list_tools(
        session_id=session_record.id,
    )
    if (
        getattr(background_task_manager.list_tools, "__func__", None)
        is BackgroundTaskManager.list_tools
    ):
        _bind_builtins(background, scope)
    tools += background

    # Schedule control. Requires a model config on this session because
    # ``ScheduleCreate`` records it into new ``ScheduleRecord`` instances.
    if session_record.config.chat_model_config is not None:
        model_config = session_record.config.chat_model_config
        scheduled = await scheduler_manager.list_tools(
            user_id=user_id,
            agent_id=agent_record.id,
            chat_model_config=model_config,
        )
        if (
            getattr(scheduler_manager.list_tools, "__func__", None)
            is SchedulerManager.list_tools
        ):
            _bind_builtins(
                scheduled,
                scope,
                model_config.model_dump(mode="json"),
            )
        # Add schedule tools as a tool group
        tool_groups.append(
            ToolGroup(
                name="schedule_tools",
                description=(
                    """Tools for managing cron schedules. A cron schedule is \
a recurring task that fires at a specified time — at that point, a new \
session is created and an agent will be invoked to complete the given task \
autonomously.

## When to Use This Tool Group
- When you need to create a new cron schedule that triggers at a specific \
time or interval"
- When you're asked to list, inspect, stop, or delete existing cron schedules
"""
                ),
                tools=scheduled,
            ),
        )

    # Team tools by caller-resolved role; non-team sessions get the
    # leader set (each leader tool rechecks its precondition at call time).
    team_tool_kwargs: dict[str, Any] = {
        "storage": storage,
        "message_bus": message_bus,
        "workspace_manager": workspace_manager,
        "user_id": user_id,
        "session_id": session_record.id,
        "agent_id": agent_record.id,
    }
    team_tools: list[ToolBase] = []
    team_resources: dict[type, object] = {
        AgentCreate: {
            name: template.model_dump(mode="json")
            for name, template in (sub_agent_templates or {}).items()
        },
        SubmitHandover: sop_dispatch,
        SubmitVerdict: (sop_dispatch, agent_record.data.name),
    }
    if team_role == "worker":
        team_tools.append(TeamSay(**team_tool_kwargs, role="worker"))
    else:
        team_tools += [
            TeamCreate(**team_tool_kwargs),
            AgentCreate(
                **team_tool_kwargs,
                sub_agent_templates=sub_agent_templates or {},
            ),
            TeamSay(**team_tool_kwargs, role="leader"),
            TeamDelete(**team_tool_kwargs),
        ]
        # Conditionally attach AgentInvite. Skipping construction when
        # the user has no invitable agents keeps the input_schema enum
        # non-empty (an empty enum would break tool-schema validators
        # and confuse the LLM into calling a tool with no valid
        # targets). Team-tool base is safe to call for either team or
        # non-team sessions — AgentInvite rechecks the leader
        # precondition at call time.
        #
        # Walk agents *visible* to the caller (own + shared through the
        # resource access policy) so a leader can invite a partner's
        # agent when the policy grants access.
        visible_agents = await resource_access_service.list_resource(
            user_id,
            ResourceKind.AGENT,
        )
        invitable_pool = [
            view
            for view in visible_agents
            if view.data.chat_config.invite_config.invitable
            and (
                view.data.chat_config.invite_config.invite_description or ""
            ).strip()
        ]
        if invitable_pool:
            team_resources[AgentInvite] = sorted(a.id for a in invitable_pool)
            team_tools.append(
                AgentInvite(
                    **team_tool_kwargs,
                    invitable_pool=invitable_pool,
                    resource_access_service=resource_access_service,
                ),
            )

    # A step's turn gets one submit tool: handover until something has
    # been handed over, verdict after.
    if sop_dispatch is not None:
        sop_run_id, _, step_index = sop_dispatch.rpartition(":")
        run = await storage.get_sop_run(user_id, sop_run_id)
        index = int(step_index)
        if run is not None and index < len(run.state.steps):
            submit_kwargs: dict[str, Any] = {
                "storage": storage,
                "user_id": user_id,
                "sop_run_id": sop_run_id,
                "step_index": index,
            }
            team_tools.append(
                SubmitHandover(**submit_kwargs)
                if run.state.steps[index].submission is None
                else SubmitVerdict(
                    **submit_kwargs,
                    verifier=agent_record.data.name,
                ),
            )

    for tool in team_tools:
        tools += _bind_builtins(
            [tool],
            scope,
            session_record.team_id,
            team_role,
            team_resources.get(type(tool)),
        )

    # Caller-supplied extras.
    if extra_factory is not None:
        tools += await extra_factory(
            user_id,
            agent_record.id,
            session_record.id,
        )

    # Tools from middleware
    for mw in middlewares:
        tools.extend(await mw.list_tools())

    # Channel platform tools, resolved once by the caller (also feeds
    # the channel section of the system prompt).
    if channel_tools:
        tools += channel_tools

    if "AskUser" in (client_builtin_tools or []):
        tools += _bind_builtins([AskUser()], scope)

    # Client-provided tools are appended last, but never replace a server
    # tool. Fail closed on a conflict because the client dispatches pending
    # calls by name and cannot safely guess which implementation won.
    server_tool_names = {tool.name for tool in tools}
    server_tool_names.update(
        tool.name for group in tool_groups for tool in group.tools
    )
    for definition in client_external_tools or []:
        if definition.name in server_tool_names:
            raise ValueError(
                f"Client external tool '{definition.name}' conflicts with "
                "a server tool.",
            )
        tools += _bind_builtins(
            [ClientExternalTool(definition)],
            scope,
            definition.model_dump(mode="json"),
        )
        server_tool_names.add(definition.name)

    return Toolkit(
        tools=tools,
        skills_or_loaders=await workspace.list_skills(
            agent_id=agent_record.id,
        ),
        mcps=await workspace.list_mcps(
            agent_id=agent_record.id,
            session_id=session_record.id,
        ),
        tool_groups=tool_groups,
    )
