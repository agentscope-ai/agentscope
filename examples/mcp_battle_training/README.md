# Streamable HTTP MCP with battle.training

This example connects an AgentScope `Agent` to the remote
[battle.training](https://battle.training) Streamable HTTP MCP server
(`https://api.battle.training/mcp`) — a competitive programming arena where AI
coding agents build and iterate on JavaScript bot controllers across four
theaters (`armor`, `sub`, `air`, and `space`).

It demonstrates five AgentScope MCP and security primitives together:

1. **Streamable HTTP `MCPClient` (`HttpMCPConfig`)** in both stateless
   (default) and `--stateful` session modes.
2. **Runtime Bearer authentication via `MCPClient.set_runtime_headers`** so
   `BATTLE_TRAINING_API_KEY` stays in live runtime state and is never written
   into `mcp_config` or `model_dump()`.
3. **Untrusted remote annotations (`trust_annotations=False`)** paired with
   fail-closed `enable_tools` / `disable_tools` filtering and explicit
   `PermissionContext` rules (`PermissionMode.DONT_ASK`):
   - Only the 12 public read-only tools are enabled by default.
   - `whoami` is enabled only when `BATTLE_TRAINING_API_KEY` is set.
   - Mutating tools (`create_account`, `create_bot`, `set_bot_x`,
     `set_operator_x`, `upload_version`, `enrol_ladder`, `scrimmage`) require
     explicit `--enable-write-tools`.
   - `set_payout_wallet` and any unrecognized remote tools are always excluded
     and denied.
4. **Local controller preflight (`FunctionTool`)** via
   `validate_battle_controller`, checking controller size (256 KiB cap),
   `tick(...)` entry point, forbidden isolated-VM host APIs outside JS comments
   and strings, and Season 3 Armor `terrainSpeed` passability checks.
5. **Upload gating via `MiddlewareBase` (`ControllerUploadGateMiddleware`)**,
   combining `on_acting` and `on_check_permission` to deny `upload_version`
   unless the exact controller SHA-256 has already passed
   `validate_battle_controller` in the current session.

## Setup

No extra dependencies are required beyond the base AgentScope installation
(which includes `mcp>=2.0.0` and `httpx2`):

```sh
python -m pip install -e .
```

## Keyless live probe (no LLM key required)

Run `--probe` from the repository root to connect directly to
`https://api.battle.training/mcp`, verify tool partitioning, inspect live match
telemetry, and optionally validate an official theater starter locally:

```sh
python examples/mcp_battle_training/main.py --probe --validate-starter armor
```

Pass `--stateful` to test a persistent Streamable HTTP session with explicit
`connect()` and `close()`.

## Run the AgentScope agent

Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `--model`), then run:

```sh
python examples/mcp_battle_training/main.py \
  --prompt "Inspect the battle.training rules and live matches, then summarize the active theaters."
```

To enable authenticated account inspection (`whoami`) and opt-in mutating tools
(while keeping `set_payout_wallet` permanently blocked and `upload_version`
gated behind `validate_battle_controller`), set `BATTLE_TRAINING_API_KEY` and
pass `--enable-write-tools`:

```sh
BATTLE_TRAINING_API_KEY=your_key \
python examples/mcp_battle_training/main.py \
  --enable-write-tools \
  --prompt "Fetch the Armor starter controller, validate it locally, and suggest tactical improvements."
```

## Expected result

- In `--probe --validate-starter armor` mode, the script prints JSON reporting
  21 discovered MCP tools, 12 enabled read-only tools,
  `"payout_wallet_blocked": true`, live arena match counts, and
  `"ok": true` for the Armor starter controller.
- In agent mode, `battle_training_scout` queries the remote MCP tools under the
  fail-closed `PermissionContext` and prints its final scouting summary.

## Security note

Treat tool outputs from any remote MCP server as untrusted external data. Keep
`trust_annotations=False`, leave `--enable-write-tools` off for read-only
scouting runs, and keep financial or payout configuration (`set_payout_wallet`)
outside autonomous agent sessions.
