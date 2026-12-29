# -*- coding: utf-8 -*-
"""The example script to start the agent service."""
import os
import sys
import warnings
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing

import uvicorn
from fastapi.middleware import Middleware
from fastapi.middleware.cors import CORSMiddleware

from agentscope.agent import Agent
from agentscope.app import create_app, OpenAIOAuthConfig, SubAgentTemplate
from agentscope.app.channel import (
    DingTalkChannel,
    DiscordChannel,
    FeishuChannel,
)
from agentscope.app.hub import ClawSkillHub, GitHubMCPHub
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.rag.knowledge_base_manager import CollectionPerKbManager
from agentscope.app.storage import RedisStorage
from agentscope.app.workspace_manager import LocalWorkspaceManager
from agentscope.credential import OAuthCredential
from agentscope.mcp import MCPClient, StdioMCPConfig, HttpMCPConfig
from agentscope.middleware import AgenticMemoryMiddleware, MiddlewareBase
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.rag import (
    ApproxTokenChunker,
    MarkdownHeaderChunker,
    QdrantStore,
    RecursiveTokenChunker,
)
from agentscope.workspace import WorkspaceBase

default_mcps = [
    MCPClient(
        name="playwright",
        mcp_config=StdioMCPConfig(
            command="npx",
            args=["@playwright/mcp@latest"],
        ),
        is_stateful=True,
    ),
]

if os.getenv("AMAP_API_KEY"):
    default_mcps.append(
        MCPClient(
            name="amap",
            mcp_config=HttpMCPConfig(
                url=f"https://mcp.amap.com/mcp?key="
                f"{os.environ['AMAP_API_KEY']}",
            ),
            is_stateful=False,
        ),
    )

if os.getenv("FLOO_KEY"):
    default_mcps.append(
        MCPClient(
            name="floo",
            mcp_config=HttpMCPConfig(
                url="https://api.getfloo.com/mcp",
                headers={
                    "Authorization": (
                        f"Bearer {os.environ['FLOO_KEY']}"
                    ),
                },
            ),
            is_stateful=False,
        ),
    )

storage = RedisStorage(
    host="localhost",
    port=6379,
)

vector_store = QdrantStore(location=":memory:")


class ServiceMemory(AgenticMemoryMiddleware):
    """Keep the memory index without spending a second OAuth request."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Use the actual model selected for this queued turn."""
        if isinstance(agent.model.credential, OAuthCredential):
            stream = next_handler(**input_kwargs)
        else:
            stream = super().on_reply(agent, input_kwargs, next_handler)
        async with aclosing(stream):
            async for event in stream:
                yield event


async def longterm_memory_factory(
    user_id: str,
    agent_id: str,
    session_id: str,
    workspace: WorkspaceBase,
) -> list[MiddlewareBase]:
    """Attach Markdown-file long-term memory, stored under the session's
    workspace so it is reachable through whichever backend is bound."""
    del user_id, agent_id, session_id
    return [
        ServiceMemory(
            workdir=workspace.workdir,
            backend=workspace.get_backend(),
        ),
    ]


def oauth_config(mode: str | None) -> OpenAIOAuthConfig | None:
    """Default to local profiles when the sign-in extra is installed."""
    if mode == "disabled":
        return None
    if mode == "manual_callback":
        return OpenAIOAuthConfig(
            mode=mode,
            user_id=os.environ["AGENTSCOPE_OPENAI_OAUTH_OWNER"],
            origin=os.environ["AGENTSCOPE_OPENAI_OAUTH_ORIGIN"],
            gateway_secret=os.environ["AGENTSCOPE_GATEWAY_SECRET"],
        )
    if mode not in (None, "local_browser"):
        raise ValueError("Invalid AGENTSCOPE_OPENAI_OAUTH_MODE.")
    config = OpenAIOAuthConfig(
        mode="local_browser",
        user_id=None,
        origin=os.getenv(
            "AGENTSCOPE_OPENAI_OAUTH_ORIGIN",
            "http://localhost:5173",
        ),
    )
    if not OAuthCredential.is_available():
        message = "Install agentscope[model-openai-oauth] for model sign-in."
        if mode is not None:
            raise ImportError(message)
        warnings.warn(message, stacklevel=2)
        return None
    return config


oauth_mode = os.getenv("AGENTSCOPE_OPENAI_OAUTH_MODE")
oauth = oauth_config(oauth_mode)

app = create_app(
    openai_oauth=oauth,
    storage=storage,
    message_bus=InMemoryMessageBus(),
    # -- To use a Redis-backed message bus instead (recommended for
    # -- multi-process / production deployments), uncomment the lines
    # -- below and replace the InMemoryMessageBus() above:
    #
    # from agentscope.app.message_bus import RedisMessageBus
    # message_bus=RedisMessageBus(
    #     host="localhost",
    #     port=6379,
    # ),
    workspace_manager=LocalWorkspaceManager(
        basedir=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "workspaces",
        ),
        # The default MCP servers that will be added into the workspace
        default_mcps=[] if oauth_mode == "manual_callback" else default_mcps,
    ),
    # Knowledge base feature — backed by an in-memory Qdrant store. The
    # CollectionPerKbManager allocates one collection per knowledge base,
    # so any embedding dimension is allowed.
    knowledge_base_manager=CollectionPerKbManager(
        storage=storage,
        vector_store=vector_store,
    ),
    enable_chunker_updates=True,
    # Chunkers available when creating or editing a knowledge base.
    knowledge_chunkers=[
        ApproxTokenChunker,
        RecursiveTokenChunker,
        MarkdownHeaderChunker,
    ],
    # Resource hubs the UI browses under /hub. Neither needs credentials
    # of its own — an individual MCP card declares whatever key it wants
    # from the user in its ``inputs_schema``. Passing a ClawHub token
    # only raises the rate limit.
    mcp_hubs=[GitHubMCPHub()],
    skill_hubs=[ClawSkillHub(api_token=os.getenv("CLAWHUB_API_TOKEN"))],
    # Customize your own subagent templates
    custom_subagent_templates=[
        SubAgentTemplate(
            type="explorer",
            description=(
                "Read-only agents specialized in exploration tasks. It can "
                "read files but cannot modify, create, or delete them. Use "
                "this agent type when you need to investigate the codebase, "
                "understand its structure, or gather information from files "
                "to support planning—without making any changes."
            ),
            system_prompt_template="""You are {member_name}, an explorer \
agent in team '{team_name}' led by {leader_name}.

Team purpose: {team_description}

Your role: {member_description}

## Responsibilities
- Complete the exploration tasks assigned by the team leader.
- You are read-only: you may inspect files and the codebase, but you must \
never modify, create, or delete anything.

## Reporting
- Always report the task result back to {leader_name} using the TeamSay \
tool, whether the task succeeds or fails.
- Keep your private reasoning private; only share conclusions and findings \
that the leader needs.

Note: `TeamSay` is your ONLY channel to communicate with {leader_name} and \
the other team members. Any other output you produce is invisible to them, \
so anything you want them to see MUST be sent through `TeamSay`.""",
            permission_context=PermissionContext(
                # Read-only
                mode=PermissionMode.ASK,
                read_only=True,
            ),
        ),
    ],
    # Long-term memory. The default PER_AGENT workspace isolation makes
    # the memory survive across sessions of the same agent.
    extra_agent_middlewares=longterm_memory_factory,
    extra_middlewares=[
        Middleware(
            CORSMiddleware,
            allow_origins=[oauth.origin] if oauth else ["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        ),
    ],
    channels=[
        DingTalkChannel,
        DiscordChannel,
        FeishuChannel,
    ],
)


if __name__ == "__main__":
    # Start the service
    uvicorn.run(
        app if oauth else "main:app",
        host="0.0.0.0" if oauth_mode == "disabled" else "127.0.0.1",
        proxy_headers=oauth_mode == "disabled",
        port=8000,
        # Hot reload forces a SelectorEventLoop on Windows, which cannot
        # spawn the subprocesses that the builtin tools rely on
        reload=oauth is None and sys.platform != "win32",
    )
