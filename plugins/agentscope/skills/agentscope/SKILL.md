---
name: agentscope
description: Build and debug Python applications with AgentScope 2.x. Use for install, Agent/console workflows, Toolkit tools, chat models, MCP clients, local skills, and agent service hubs.
---

# AgentScope 2.0

AgentScope is an open-source Python framework for LLM agent applications,
from a single tool-using agent to multi-agent systems and a FastAPI agent
service. Prefer the APIs and examples in this repository (or the installed
package) over inventing orchestration.

Layers:

- **SDK:** `Agent`, models, messages, `Toolkit`, MCP, skills, middleware,
  memory, RAG, pipelines, workspaces.
- **Service:** `agentscope.app.create_app` — sessions, storage, teams,
  channels, MCP/Skill hubs, Web UI (`examples/web_ui`).

This skill targets **AgentScope 2.x**. `agentscope-runtime` and
`agentscope-studio` are not compatible with 2.x.

Companion skills in this plugin: `agentscope-tools`, `agentscope-models`,
`agentscope-mcp-hub`.

## Installation

Python **3.11+** required.

```bash
uv pip install agentscope
# from a checkout:
uv pip install -e .
# service + Redis example:
uv pip install 'agentscope[service,storage-redis]'
# or the kitchen sink:
uv pip install 'agentscope[full]'
```

Set provider keys before running demos (for example `DASHSCOPE_API_KEY`).

## First agent (console)

```python
import asyncio
import os

from agentscope.agent import Agent
from agentscope.console import launch_console
from agentscope.credential import DashScopeCredential
from agentscope.model import DashScopeChatModel
from agentscope.tool import Bash, Edit, FunctionTool, Glob, Grep, Read, Toolkit, Write


def add(a: int, b: int) -> str:
    """Add two integers.

    Args:
        a: First integer.
        b: Second integer.
    """
    return str(a + b)


async def main() -> None:
    agent = Agent(
        name="Friday",
        system_prompt="You are a helpful assistant named Friday.",
        model=DashScopeChatModel(
            credential=DashScopeCredential(
                api_key=os.environ["DASHSCOPE_API_KEY"],
            ),
            model=os.environ.get("DASHSCOPE_MODEL", "qwen3.6-plus"),
            stream=True,
        ),
        toolkit=Toolkit(
            tools=[
                FunctionTool(add),
                Bash(),
                Grep(),
                Glob(),
                Read(),
                Write(),
                Edit(),
            ],
        ),
    )
    await launch_console(agent)


asyncio.run(main())
```

Workspace-backed coding agents (tools + skills + offloader) follow
`examples/console/main.py`: open a `LocalWorkspace`, pass
`await workspace.list_tools()` / `list_skills()`, and set
`offloader=workspace`.

## Core APIs

- `Agent` — reasoning/acting loop. `reply()` returns a final `Msg`;
  `reply_stream()` yields events. `launch_console()` handles terminal UI,
  tool confirmation, and Ctrl+C.
- Models take a **credential** + `model=...`. Formatters live on the model;
  do not pass a formatter into `Agent`.
- `Toolkit(tools=..., mcps=..., skills_or_loaders=...)` registers tools,
  MCP clients, and skill directories. Wrap callables with `FunctionTool`.
- Messages: `UserMsg` / `AssistantMsg` / `SystemMsg`; multimodal via
  `DataBlock` + `URLSource` / `Base64Source`.
- Events describe execution (tool calls, confirmation). Consume
  `reply_stream()` and resume with confirmation/external-execution result
  events when needed. `FunctionTool` requests permission by default.

Programmatic reply:

```python
from agentscope.message import UserMsg

result = await agent.reply(UserMsg(name="user", content="Hello!"))
print(result.get_text_content())
```

## Working from a checkout

```bash
git clone --branch main https://github.com/agentscope-ai/agentscope.git
# or update an existing tree carefully:
git -C agentscope status --short
git -C agentscope pull --ff-only origin main
```

Start from `examples/<topic>/`, read its README, then follow imports into
`src/agentscope/`. Prefer framework building blocks over reimplementation.

Useful paths:

- `src/agentscope/agent/` — Agent, configs, realtime
- `src/agentscope/tool/` — Toolkit, builtins, adapters
- `src/agentscope/model/` / `credential/` — providers
- `src/agentscope/mcp/` — MCPClient
- `src/agentscope/skill/` — LocalSkillLoader
- `src/agentscope/app/` — service, hubs, storage, channels
- `examples/console`, `examples/agent_service`, `examples/web_ui`

## Agent service (brief)

See `examples/agent_service/README.md` and
[references/deployment_guide.md](references/deployment_guide.md). Minimal
shape: Redis storage + message bus + workspace manager via `create_app`,
then `uvicorn`. Wire `mcp_hubs=[GitHubMCPHub()]` and
`skill_hubs=[ClawSkillHub(...)]` when browsing hubs from the UI.

## Troubleshooting

- **Import / API mismatch:** inspect the installed package, not memory of
  older 1.x APIs. Use the scripts below.
- **Missing optional deps:** extras are lazy (`service`, `model-gemini`,
  `workspace-docker`, …). Read `pyproject.toml` and install only what you need.
- **Stateful MCP in Toolkit:** connect with `await client.connect()` before
  constructing `Toolkit(mcps=[client])`.
- **No API key:** demos that use DashScope need `DASHSCOPE_API_KEY`.
- **Offline checks:** use a fake/local model path; do not treat that as a
  live provider or Redis/container verification.

## Resources

- Docs: https://docs.agentscope.io/
- Repo: https://github.com/agentscope-ai/agentscope
- Multi-agent patterns: [references/multi_agent_orchestration.md](references/multi_agent_orchestration.md)
- Deployment: [references/deployment_guide.md](references/deployment_guide.md)

### Scripts

```bash
python plugins/agentscope/skills/agentscope/scripts/view_module_signature.py --module agentscope.agent.Agent
bash plugins/agentscope/skills/agentscope/scripts/view_pypi_latest_version.sh
```

Adjust the path to wherever this skill is installed.
