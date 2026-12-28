# Realtime Voice Agent

Talk to a DashScope speech-to-speech model through your microphone.
`local_mic.py` wires up the three pieces of `agentscope.realtime`:

- `DashScopeAudioRealtimeModel` / `DashScopeRealtimeModel` — the provider
  session, resolved from the model card so any listed model works.
- `LocalAudioTransport` — the sound card: capture, playback, playout
  accounting and a short fade when the reply is cut off.
- `RealtimeAgent` — the turn-taking state machine in between: barge-in,
  tool calls with permission prompts, per-turn latency metrics.

The agent owns the model session, you own the transport, and one
`agent.reply_stream(transport)` borrows both until the transport ends.

The conversation is shown by `agentscope.tui`: `launch_realtime_ui()` renders
the events of that stream — what you said, what the agent replied, the tools
it called — and hands what you confirm or type back to `agent.send()`. The
audio itself never reaches the view; the transport plays it.

## Prerequisites

- Python 3.11 or newer
- AgentScope with the realtime and TUI extras:

  ```bash
  pip install "agentscope[realtime,realtime-local,tui]"
  ```

  `sounddevice` needs PortAudio: it is bundled on macOS and Windows; on
  Debian/Ubuntu run `apt install libportaudio2`.
- A DashScope API key with access to a realtime model.

## Run

```bash
export DASHSCOPE_API_KEY=sk-...
python examples/realtime/local_mic.py
```

Speak, hear the reply, and speak over it to interrupt. `Ctrl-Q` quits.

### Qwen Audio Live

Use a Beijing workspace API key and its matching endpoint. Replace
`<workspace-id>` with the workspace ID. The local example uses `qwen-plus`
for delegated tasks unless you set `DASHSCOPE_LIVE_BACKEND_MODEL`.

```bash
export DASHSCOPE_BASE_URL="https://<workspace-id>.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
REALTIME_MODEL=qwen-audio-3.1-live python examples/realtime/local_mic.py
```

The frontend streams audio and captions while the chat agent runs tools.
Use the existing confirmation cards to approve tools. The Web UI uses the
current session's Chat model. Stopping local playback leaves tasks running
and further audio may arrive. See the [Live protocol](https://docs.bailian.console.aliyun.com/zh/model-studio/qwen-audio-live).

Each delegation runs once. Provide the complete task in one request.
If a task changes while it is pending, the agent interrupts it. Ask again
as a new task. Actions already submitted to tools cannot be undone.

### GPT-Live prototype

The GPT-Live integration uses a server-side WebSocket and client delegation.
The local example builds a chat agent from the selected backend model; the Web
UI automatically reuses the session's current Chat model and tools:

```bash
export OPENAI_API_KEY=sk-...
export OPENAI_LIVE_BACKEND_MODEL=your-responses-model
python examples/realtime/openai_live_local.py
```

This integration supports continuous full-duplex audio, independent user and
assistant captions, and application-managed task execution through the normal
AgentScope chat agent.

The default model is `qwen-audio-3.0-realtime-plus`. Any card listed for the
credential works; the class is looked up from the card, the same way the
service layer does it:

```bash
REALTIME_MODEL=qwen3.5-omni-flash-realtime python examples/realtime/local_mic.py
```

An unknown name prints the available ones.

### DashScope workspace endpoint

`qwen3.8-omni-flash-realtime` requires the endpoint bound to the same
DashScope workspace as the API key. Set `DASHSCOPE_BASE_URL` to the HTTPS
Chat Completions base URL (not the WebSocket URL):

```bash
export DASHSCOPE_BASE_URL=https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1
REALTIME_MODEL=qwen3.8-omni-flash-realtime python examples/realtime/local_mic.py
```

The credential uses that URL for Chat Completions. For realtime sessions,
the adapter keeps the same workspace host and derives this WebSocket URL:

```text
wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime
```

For the Singapore region, use the corresponding workspace URL:

```bash
export DASHSCOPE_BASE_URL=https://{WorkspaceId}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
```

### Tools

The example registers `Bash`, `Edit`, `Write` and `Read`. When the model calls
one that needs permission, the composer is replaced by an approval card
showing the call and its arguments; pick an answer with the arrow keys and
`Enter`. Audio keeps flowing while the card is up, and the agent gives up on
an unanswered one after five minutes.

## Voice control with Playwright MCP

[playwright_mcp.py](playwright_mcp.py) lets you control an isolated Chrome
window by voice. The terminal shows the transcript and tool calls.

In addition to the [prerequisites](#prerequisites), install Google Chrome
and Node.js with `npx` on a desktop with a graphical display. On the first
run, `npx` downloads `@playwright/mcp@0.0.88`.

This example uses `qwen3.8-omni-flash-realtime` in both modes. Set
`DASHSCOPE_API_KEY` and follow the [workspace endpoint instructions](#dashscope-workspace-endpoint)
to set `DASHSCOPE_BASE_URL` for the same workspace and region.

> **Browser actions run without confirmation.** DashScope receives your
> audio, page text and URLs. Use public information only. Stop if a site
> asks you to sign in, complete a verification step or authorize a payment.

### Browse the web

```bash
python examples/realtime/playwright_mcp.py
```

Chrome opens Google. Searches always open Google results in the current
tab, even after you navigate to another site. Try one command at a time.

| Action | Example voice command |
| --- | --- |
| Search | "Search for AgentScope." |
| Navigate | "Open example.com." |
| Open a new tab | "Open example.com in a new tab." |
| List tabs | "List the open tabs." |
| Switch tabs | "Switch to the first tab." |
| Close a tab | "Close the second tab." |
| Go back | "Go back to the previous page." |
| Use the keyboard | "Press the left, up and right arrow keys in order." |

The agent can group 2–12 presses of the arrow keys, Page Up or Page Down
in one call. Interrupting stops the remaining presses. A key already sent
can still take effect.

For key presses and back navigation, the model can set `silent=true`.
The tool then sets `realtime_end_reply` so a single successful call can
end the turn without a spoken reply. The model can also describe an action
it skipped. Check the tool log and the page before repeating a command.

### Practice on a local page

```bash
python examples/realtime/playwright_mcp.py --local
```

This mode limits Chrome to the [practice page](playwright/index.html).
The agent can only read page snapshots and click elements. Voice processing
still uses DashScope.

1. Say "Click Turn page." Check that **Page 2** shows **No selection**.
2. Say "Click the Target button and read the selected number aloud."
   Compare the spoken number with the one on the page.

In either mode, press `Ctrl-Q` to close the terminal UI and its browser.

## Tips

- **Use headphones.** With speakers, the microphone picks up the agent's own
  voice; the provider's VAD then hears "the user" start speaking and cuts the
  reply off — the agent interrupts itself. `LocalAudioTransport` does no echo
  cancellation (a browser would), so headphones are the fix.
- **Do not route both directions through one Bluetooth headset.** macOS
  switches AirPods and similar devices to the hands-free profile when they
  are used for input and output at once, and PortAudio's separate
  input/output streams on that device often produce no sound. Pick devices
  by index from `python -m sounddevice`, e.g. the headset's microphone with
  the built-in speakers:

  ```bash
  REALTIME_INPUT_DEVICE=3 REALTIME_OUTPUT_DEVICE=2 python examples/realtime/local_mic.py
  ```

- **Silence is fine.** DashScope closes a session after about three minutes
  without a response. The example logs that it happened and keeps the
  microphone open; the next thing you say reconnects the model, with the
  transcript so far appended to the system prompt so the model keeps the
  thread.
- **Model limits are per turn, not per token.** `qwen3-omni-flash-realtime`
  remembers eight turns, `qwen3.8-omni-flash-realtime` one hundred turns or
  six hundred seconds of audio, and `qwen-audio-3.0-realtime-*` fifty turns;
  older turns are dropped silently on the provider side. The cards under
  `agentscope/realtime/_dashscope/` list each model's limits.
- **Typed input** only works on models that accept text
  (`qwen-audio-3.0-realtime-*`); the Omni models are audio-in only, and the
  composer is disabled for them.
