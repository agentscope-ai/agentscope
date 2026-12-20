# Local FinShield workspace

This contribution branch targets native Windows, macOS, and Linux. The
adapter is under review and is not part of an official AgentScope release.
Native acceptance must be recorded separately for each OS and architecture.

FinShield supplies the native execution boundary: AppContainer on Windows,
Seatbelt on macOS, and the bubblewrap-based runtime on Linux. AgentScope's
controller stays outside that boundary; workspace commands, file operations,
skills, and local stdio MCP servers execute through the selected runtime.
The selected policy determines access. This is not a virtual machine.

## Install and prepare

1. Install FinShield using the [public installation guide](https://finshield.finogeeks.club/en/getting-started/install.html).
2. Select an existing policy and complete the normal host setup. On Windows,
   select the prepared Effective YAML for the installed runtime. The adapter
   does not install the runtime, request elevation, or change authorization.
3. Install this AgentScope branch in a Python environment readable and
   executable under that policy. Keep its interpreter and package code outside
   payload-writable directories. The worker requires the same AgentScope
   version as the controller.

```shell
python -m pip install "agentscope @ git+https://github.com/GenTang/agentscope@codex/finshield-workspace"
```

Choose a workspace parent already writable by the selected policy. Host-created
private temporary directories can have restrictive ACLs on Windows. Let the
workspace initialize its own directory below the allowed parent.

Linux requires the runtime's native dependencies and the selected policy's
enforced user/mount namespace and seccomp configuration. Older runtime releases
may require explicit `FINSAFE_BWRAP_USERNS`, `FINSAFE_BWRAP_HARDEN_ARGV`,
`FINSAFE_BWRAP_SECCOMP`, and `FINSAFE_BWRAP_SECCOMP_PROFILE` launch settings;
follow the installation and policy documentation for that exact release.
The adapter refuses missing or degraded native execution evidence.
Explicit helper, supervisor, Landlock shim and delegated cgroup-root settings
are preserved when selecting an installed Linux runtime bundle. Controller
model credentials are not inherited.

The public macOS 0.12.9 runtime reports requested/actual tiers instead of the
common `degraded_execution` field. That older schema is accepted only with both
tiers equal to `b`, the enforced Seatbelt backend, `sandbox_exec_launched`, a
valid profile digest, `mac-seatbelt` as the resolved profile, and no fallback.
Explicit degradation and incomplete evidence are rejected. The worker also
checks its own native confinement before importing AgentScope.

## Use the SDK

Set `FINSHIELD_EXECUTABLE`, `FINSHIELD_POLICY_PATH`, and `FINSHIELD_WORKDIR`
to native absolute paths on this host, then run:

```python
import asyncio
import os
import sys

from agentscope.tool import Toolkit
from agentscope.workspace import FinShieldWorkspace


async def main():
    async with FinShieldWorkspace(
        executable=os.environ["FINSHIELD_EXECUTABLE"],
        policy_path=os.environ["FINSHIELD_POLICY_PATH"],
        python=sys.executable,
        workdir=os.environ["FINSHIELD_WORKDIR"],
    ) as workspace:
        backend = workspace.get_backend()
        path = backend.join_path(workspace.workdir, "result.txt")
        await backend.write_file(path, b"Hello from FinShield")
        print((await backend.read_file(path)).decode())
        toolkit = Toolkit(tools=await workspace.list_tools())
        # Bind toolkit to the existing AgentScope Agent as usual.


asyncio.run(main())
```

Windows tools use PowerShell. macOS/Linux tools use Bash. An optional protected
interpreter is selected explicitly through `python`; Glob and skill helpers
use that interpreter rather than assuming `python3` is on PATH. Grep requires
`rg` installed and executable inside the selected policy.

For an AgentScope service, install the `service` extra and use
`FinShieldWorkspaceManager` from `agentscope.app.workspace_manager`. It takes
`basedir`, `executable`, `policy_path`, and `python`, plus the normal isolation
policy. Closing a workspace retains its files; `reset()` clears AgentScope's
owned skills, sessions, offloaded data, and MCP declarations. Separate
directories do not by themselves establish cross-user kernel isolation.

## Local MCP servers

Pass normal `MCPClient` / `StdioMCPConfig` declarations through `default_mcps`
or `workspace.add_mcp()`. The adapter wraps only the live transport. The
original server declaration remains what is persisted and restored.

The protected worker consumes bootstrap configuration before launching the
MCP server. Windows keeps the existing environment bootstrap. POSIX uses a
private request file and digest inside the workspace, so an unchanged policy
can keep its environment passthrough list empty. Request files are removed
after consumption or a failed launch. Initial workspace creation places the
request in its nearest existing parent; select an already allowed parent.
Host-private `/tmp` files need not be exposed to the sandbox.

Stdio remains a live MCP channel, not a captured JSON execution envelope.
Explicit MCP environment entries are delivered to the protected server; host
model and publisher credentials are excluded from the default launcher
environment. HTTP MCP is currently rejected rather than connected from the
ordinary host.

## Verify the selected installation

Set these fixture inputs explicitly:

| Variable | Value |
| --- | --- |
| `FINSHIELD_NATIVE` | `1` |
| `FINSHIELD_EXECUTABLE` | Installed native CLI path |
| `FINSHIELD_POLICY_PATH` | Existing selected policy; prepared YAML on Windows |
| `FINSHIELD_PYTHON` | Protected interpreter containing this AgentScope build |
| `FINSHIELD_TEST_ROOT` | Existing allowed parent for owned test workspaces |
| `FINSHIELD_DENIED_PATH` | Optional host-existing owned canary denied for the selected operation; its filename starts with `agentscope-denied-canary-` |
| `FINSHIELD_DENIED_OPERATION` | `read` (default) or `write`, matching the selected policy |
| `FINSHIELD_NATIVE_GREP` | Set to `1` only when native `rg` is installed and executable under the policy |

```shell
python -m pytest tests/finshield_native_test.py -q
```

The suite checks binary file effects, command exit status, shell/Read/Write/Edit
tools, Glob, deadlines, task cancellation, and a real MCP tool invocation with
an explicit server environment and marker file. It verifies that the MCP server
and cancelled/timed-out commands have ended their owned lifetimes. POSIX checks
unique file locks held until process exit, including a child inheriting the
command's pipes. Each lock is checked while the process is active and again
after shutdown. Windows also checks a descendant that inherits output pipes;
its command worker assigns a suspended process to a nested job before resume.
Diagnostic PIDs can belong to a private Linux PID namespace;
they are never used to query or signal host processes. Windows checks its global
process IDs read-only. POSIX commands own a process group; cancellation
first lets the native worker drain that group before a forced launcher stop.

The optional denial case tests the explicitly selected operation on an owned
canary. The write variant also verifies that the original content is unchanged.
Never select a real sensitive file. Linux's read-only base can expose ordinary
readable files outside the writable scope, so their location alone does not
promise a read denial: choose `write` for such a fixture. Sensitive-read controls
follow the selected native policy. The optional Grep case requires the installed
`rg` fixture. Report skipped cases separately.

The suite creates uniquely named test directories and removes them through the
selected native runtime. Without the explicit fixture, tests are skipped; that
is not native acceptance.

File streaming and skill archive upload currently buffer each request in
memory. There is no automatic runtime installation, policy change, retry on a
weaker backend, idle eviction, or migration of user data. Native validation of
additional policy profiles, OS versions and architectures remains necessary.
