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
and complete its host setup. Windows requires its normal managed preparation;
Linux requires the runtime's enforced namespace and seccomp configuration.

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
separate data directory. Files remain after closing. Obtain its tools with
`await workspace.list_tools()` when configuring an Agent's `Toolkit`.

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

Windows uses FinShield's prepared policy. On macOS/Linux, a configured
AgentScope policy is used when present; otherwise the adapter prepares a
short-lived policy with writes scoped to its workspace and read access to
Python and SDK code. Existing policy files are not rewritten.

> **Limits**
>
> - The built-in Unix workspace policy uses the host network. Pass your own
>   `policy_path` to select different file or network rules.
> - Grep requires `rg` installed and allowed by the selected policy.
> - MCP connections through this workspace support local stdio.
