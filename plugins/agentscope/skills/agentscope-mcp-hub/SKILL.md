---
name: agentscope-mcp-hub
description: Use AgentScope MCP clients (stdio/HTTP) in a Toolkit and browse/install resources via GitHubMCPHub and ClawSkillHub in the agent service. Use for MCP wiring or Skill Hub setup.
---

# MCP clients and Skill Hub

AgentScope has two related surfaces:

1. **SDK `MCPClient`** — connect to MCP servers and register their tools
   on a `Toolkit`.
2. **Service hubs** — `GitHubMCPHub` / `ClawSkillHub` let the agent
   service UI browse registries and install into a workspace library.

This plugin does **not** ship a first-party MCP server; it teaches how
to use AgentScope's MCP client and hubs.

## MCPClient (SDK)

```python
from agentscope.mcp import MCPClient, HttpMCPConfig, StdioMCPConfig
from agentscope.tool import Toolkit

# Stateful STDIO (must connect before Toolkit)
fs = MCPClient(
    name="file_system",
    is_stateful=True,
    mcp_config=StdioMCPConfig(
        command="npx",
        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    ),
)
await fs.connect()

# Stateless HTTP (no connect)
weather = MCPClient(
    name="weather",
    is_stateful=False,
    mcp_config=HttpMCPConfig(url="https://example.com/mcp"),
)

toolkit = Toolkit(mcps=[fs, weather])
# ... use agent ...
await fs.close()
```

Rules from `MCPClient` / `Toolkit`:

- STDIO MCP **must** be stateful.
- HTTP MCP may be stateful or ephemeral (`is_stateful=False`).
- `enable_tools` / `disable_tools` filter the tool list.
- Passing a disconnected stateful client into `Toolkit` raises.

Service example defaults (`examples/agent_service/main.py`): Playwright
via STDIO `npx @playwright/mcp@latest`, optional Amap HTTP MCP when
`AMAP_API_KEY` is set — passed as `LocalWorkspaceManager(default_mcps=...)`.

## Local agent skills vs Skill Hub

| Mechanism | API | Role |
|---|---|---|
| Local skills | `Toolkit(skills_or_loaders=...)` / `LocalSkillLoader` | Load `SKILL.md` trees from disk into one agent |
| Skill Hub | `ClawSkillHub` on `create_app(skill_hubs=...)` | Browse/install skills into the service library |
| MCP Hub | `GitHubMCPHub` on `create_app(mcp_hubs=...)` | Browse GitHub MCP Registry cards for workspaces |

## Hubs on the agent service

```python
import os

from agentscope.app import create_app
from agentscope.app.hub import ClawSkillHub, GitHubMCPHub
from agentscope.app.message_bus import InMemoryMessageBus
from agentscope.app.storage import RedisStorage
from agentscope.app.workspace_manager import LocalWorkspaceManager

app = create_app(
    storage=RedisStorage(host="localhost", port=6379),
    message_bus=InMemoryMessageBus(),
    workspace_manager=LocalWorkspaceManager(basedir="./workspaces"),
    mcp_hubs=[GitHubMCPHub()],
    skill_hubs=[ClawSkillHub(api_token=os.getenv("CLAWHUB_API_TOKEN"))],
)
```

Notes from the service example:

- Hubs are exposed under the service `/hub` UI routes.
- Individual MCP cards declare any keys they need in `inputs_schema`.
- A ClawHub token is optional; it mainly raises rate limits.

## Troubleshooting

- **Toolkit init error about MCP:** call `await client.connect()` for
  stateful clients first.
- **STDIO process fails:** check `command`/`args`/`env`/`cwd` on
  `StdioMCPConfig`; ensure `npx`/binaries exist.
- **Hub empty in UI:** confirm `mcp_hubs` / `skill_hubs` were passed to
  `create_app` and the Web UI points at the running service.

## Where to look

- `src/agentscope/mcp/` — client + configs
- `src/agentscope/app/hub/` — GitHubMCPHub, ClawSkillHub
- `examples/agent_service/main.py` — wired defaults
- Docs: https://docs.agentscope.io/latest/en/deploy/hub/overview
