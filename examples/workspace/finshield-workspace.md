---
pageType: task
---

# Use local FinShield with AgentScope

[简体中文](finshield-workspace_zh.md)

Applies to Windows, macOS, and Linux with FinShield 0.12.9 and Python 3.11+.

Run AgentScope tool commands and file operations through your locally installed
FinShield runtime. A standard installation needs no path arguments in your code.

## Install

Install AgentScope in the Python environment you will use:

```shell
python -m pip install --upgrade agentscope
```

Follow the [FinShield installation guide](https://github.com/finogeeks/finsafe/blob/main/docs/en/getting-started/install.md)
and complete the host setup for your operating system.

## Run

Save this as `demo.py`:

```python
import asyncio

from agentscope.workspace import FinShieldWorkspace


async def main():
    # Standard installation: no executable, policy, or directory to fill in.
    async with FinShieldWorkspace() as workspace:
        backend = workspace.get_backend()
        path = backend.join_path(workspace.workdir, "hello.txt")
        await backend.write_file(path, b"Hello from FinShield")
        print((await backend.read_file(path)).decode())
        print(f"File saved to: {path}")


asyncio.run(main())
```

Run it in the same Python environment:

```shell
python demo.py
```

It prints `Hello from FinShield` and the location of `hello.txt`.
The workspace automatically selects the installed CLI, current Python, and a
separate data directory. Files remain after closing.

## Give sandbox tools to an Agent

`Toolkit` is the Agent's collection of tools. Populate it with the tools from
`FinShieldWorkspace` so their execution goes through FinShield.

Reuse your already configured AgentScope chat model as `model`. This example
prepares a task file and asks the Agent to read it using the `Read` tool:

```python
from agentscope.agent import Agent
from agentscope.message import UserMsg
from agentscope.tool import Toolkit
from agentscope.workspace import FinShieldWorkspace


async def run_agent(model):
    async with FinShieldWorkspace() as workspace:
        backend = workspace.get_backend()
        path = backend.join_path(workspace.workdir, "todo.txt")
        await backend.write_file(
            path,
            "Install FinShield\nConnect AgentScope\n".encode("utf-8"),
        )

        # These tools are already bound to FinShield's execution backend.
        toolkit = Toolkit(tools=await workspace.list_tools())
        agent = Agent(
            name="assistant",
            system_prompt="Use the Read tool before answering about the file.",
            model=model,  # Reuse your existing model configuration.
            toolkit=toolkit,
        )
        reply = await agent.reply(
            UserMsg("user", f"Read {path} and tell me the pending tasks."),
        )
        print(reply.get_text_content())
```

Call `await run_agent(model)` from your existing async application. The Agent
can read the file through its tool and answer from the two task lines. Other
tool commands and file operations use the same FinShield workspace.

## Optional overrides

Keep the zero-argument constructor for normal use. If a custom installation
cannot be discovered, supply `executable`. These examples use Windows paths;
use native absolute paths on macOS or Linux.

```python
workspace = FinShieldWorkspace(
    # Custom install not discovered? Uncomment and set the executable path:
    # executable=r"D:\Apps\FinSAFE\finsafe.exe",
    # Want to use an existing custom policy? Uncomment and select its file:
    # policy_path=r"D:\Policies\agentscope.yaml",
    # Want a stable directory of your choosing? Uncomment and set it:
    # workdir=r"D:\AgentData\my-agent",
)
```
