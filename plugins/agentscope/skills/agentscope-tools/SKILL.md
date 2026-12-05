---
name: agentscope-tools
description: Compose AgentScope Toolkit tools — FunctionTool, ToolBase, builtin shell/file tools, tool groups, workspace-bound tools, and skill loaders. Use when adding or debugging agent tools.
---

# AgentScope tools

`Toolkit` registers Python tools, MCP clients, and agent skills for an
`Agent`. Skills are not callable tools: the agent must use the builtin
skill viewer tool to read a skill's `SKILL.md`, then follow it.

## Toolkit construction

```python
from agentscope.tool import (
    AskUser,
    Bash,
    Edit,
    FunctionTool,
    Glob,
    Grep,
    Read,
    Toolkit,
    Write,
)
from agentscope.skill import LocalSkillLoader

toolkit = Toolkit(
    tools=[
        FunctionTool(my_func, is_read_only=True),
        Bash(),
        Grep(),
        Glob(),
        Read(),
        Write(),
        Edit(),
        AskUser(),
    ],
    skills_or_loaders=[
        "./skills",  # directory of skill folders, or
        LocalSkillLoader("./skills", scan_subdir=True),
    ],
    # mcps=[connected_or_stateless_clients],
)
```

Constructor notes (from `Toolkit.__init__`):

- Tools / skills / mcps land in the reserved `"basic"` tool group.
- Do not also pass a `ToolGroup(name="basic", ...)`.
- Stateful `MCPClient` instances must already be connected.

## FunctionTool

Wrap a plain function. Docstrings drive the JSON schema (`Args:` style).

```python
def search(query: str, limit: int = 5) -> str:
    """Search the knowledge base.

    Args:
        query: Search string.
        limit: Max hits to return.
    """
    ...

FunctionTool(
    search,
    name="search",          # optional override
    is_read_only=True,      # skips write-style permission prompts when true
    is_concurrency_safe=True,
)
```

For class-based tools, subclass `ToolBase` / `ParamsBase` (see
`src/agentscope/tool/_base.py` and builtins under `_builtin/`).

## Builtin coding tools

| Tool | Role |
|---|---|
| `Bash` / `PowerShell` | Shell execution |
| `Read` / `Write` / `Edit` | File IO |
| `Glob` / `Grep` | Search |
| `AskUser` | Structured user questions |
| `TaskCreate` / `TaskUpdate` / `TaskGet` / `TaskList` | Plan tracking |
| `ResetTools` | Meta tool to (de)activate tool groups |

Bind filesystem tools to a workspace backend when using
`LocalWorkspace` — prefer `await workspace.list_tools()` as in
`examples/console/main.py` so paths stay inside the workdir.

## Skills on the toolkit

- A skill directory contains `SKILL.md` with YAML frontmatter `name` and
  `description`.
- `LocalSkillLoader(directory, scan_subdir=False)` loads one level;
  set `scan_subdir=True` to recurse.
- Registered skills appear in the system skill instruction; the agent
  opens them via the skill viewer tool, then uses ordinary tools.

## Permissions

`FunctionTool` requests confirmation by default. Console: `y` once,
`a` accept suggested rules. Service demos use `PermissionContext` /
`PermissionMode` (see `examples/agent_service/main.py` explorer
template). Bypass/explore modes exist for trusted or read-only agents.

## Where to look

- `src/agentscope/tool/` — Toolkit, adapters, builtins
- `src/agentscope/skill/` — Skill + LocalSkillLoader
- `examples/console/main.py` — workspace tools + skills
- Docs: https://docs.agentscope.io/latest/en/building-blocks/tool/overview
