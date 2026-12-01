# Agent Service

Agent service is a FastAPI-based, multi-tenant and multi-session service built with AgentScope 2.0.

This example demonstrates

- how to set up the agent service with Redis storage, and
- how to launch the service and its companion Web UI

Details about the agent service please refer to the [tutorial](https://docs.agentscope.io/latest/en/deploy/agent-service).

## Prerequisites

- Python ≥ 3.11
- Node.js ≥ 20 with `npx`
- [optional] Gaode/AMap API key in `AMAP_API_KEY` (for the `amap` MCP)

## Quickstart

Install AgentScope from PyPI or source:

```bash
uv pip install "agentscope[full]"
# or
# uv pip install -e ".[full]"
```

Install Redis and start it as backend storage:

```bash
# macOS (Homebrew)
brew install redis
brew services start redis

# Linux (systemd)
sudo apt install redis-server
sudo systemctl start redis-server

# Docker (cross-platform)
docker run --rm -p 6379:6379 redis:7
```

Start the agent service:

```bash
cd examples/agent_service

python main.py
```

Launch the Web UI in a separate terminal to experience a chat-style interface:

```bash
cd examples/web_ui/

pnpm install
# or npm install

# Run in dev mode
pnpm dev
```

After that, you can set the API endpoint `http://localhost:8000` in the Web UI and start experiencing the agent service.

<img src="https://gw.alicdn.com/imgextra/i2/O1CN01Phmg1G1brIVC8WXyU_!!6000000003518-2-tps-2938-1736.png" alt="Web UI Screenshot" width="100%">

## Human-in-the-loop over HTTP

Use [human_in_the_loop.py](human_in_the_loop.py) with a new session and a
tool-capable chat model configured in the Web UI. Use the same username
as in the Web UI. The agent ID and session ID are also available in the
`GET /agents/` and `GET /sessions/?agent_id=...` API responses, respectively.
Keep this demo session idle in the Web UI while running the script.

```bash
uv pip install httpx-sse
python human_in_the_loop.py --user-id YOUR_USERNAME --agent-id YOUR_AGENT_ID --session-id YOUR_SESSION_ID
```

The client subscribes to `GET /sessions/{session_id}/stream` and sends a
picnic-planning message to `POST /chat/` with `AskUser` enabled. When the
agent calls `AskUser`, it parks the reply and emits
`REQUIRE_EXTERNAL_EXECUTION`. Enter your approval or feedback in the
terminal. The client posts an `ExternalExecutionResultEvent` to `/chat/`
with the same `reply_id` and the answer for each pending tool call.

The next message parks a second reply. The client checks the session status,
then calls `POST /sessions/{session_id}/interrupt` with the pending
`reply_id`. HTTP 202 acknowledges the request. After the stream confirms
`REPLY_END` with `finished_reason="interrupted"`, the client submits a new
message to the same `session_id`, so the agent can revise the earlier plan
using the existing conversation history. The interrupt endpoint also accepts
actively generating replies.

Run this example against a single local service worker with the in-memory
message bus shown above. In multi-process deployments, use a shared message
bus so the stream and interrupt requests can reach the worker handling the
reply.

## What Next

- You can customize the service in `main.py` by adding your own MCPs, middlewares, or workspace manager implementations.

- Experience the agent service, including
    - human-in-the-loop interactions & permission system
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01vGGiBw20agWwpzmjy_!!6000000006866-2-tps-2934-1732.png" alt="Permission System" width="100%">

    - schedule tasks
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01Xi3Qw71E2haKKu4z0_!!6000000000294-2-tps-2932-1738.png" alt="Schedule Tasks" width="100%">

    - and more! (stay tuned for future updates)
