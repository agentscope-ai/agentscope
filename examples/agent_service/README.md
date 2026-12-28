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

## Optional ChatGPT sign-in

Leave `AGENTSCOPE_OPENAI_OAUTH_MODE` unset to keep the default service.
Both sign-in modes require a trusted single owner, one App worker and
`agentscope[model-openai-oauth]`. Install the extras from this checkout.
Keep Redis private. The SDK stores encrypted credentials under the service
account's AgentScope configuration directory. Use an OS keyring and keep
the service account and installation ID stable across restarts.

### Desktop

Start Redis and install the Web UI dependencies as above. From the repository
root, start the App with these environment variables in a POSIX shell.

```bash
export AGENTSCOPE_OPENAI_OAUTH_MODE=local_browser
export AGENTSCOPE_OPENAI_OAUTH_OWNER=owner
export AGENTSCOPE_OPENAI_OAUTH_ORIGIN=http://127.0.0.1:5173
python examples/agent_service/main.py
```

In a second terminal, run `pnpm --dir examples/web_ui/frontend dev --host 127.0.0.1 --port 5173 --strictPort`.
Open `http://127.0.0.1:5173`, enter `http://127.0.0.1:8000` and the configured
username, then choose **Credentials → ChatGPT OAuth**. Complete sign-in in
the system browser within three minutes. In a personal chat, explicitly
select a model under that connection. The available models depend on the
account. Only use this setup on a trusted desktop. A local process can
supply the same headers as the UI.

### Experimental manual callback

Use only for controlled testing on a single-owner server. This flow relies
on the browser retaining the full URL after a failed loopback navigation.
Cross-device sign-in and container persistence still require validation.

1. Put the entire site behind an authenticated HTTPS gateway. Keep the
   backend on loopback, unreachable by browsers. Set the mode to
   `manual_callback`, set the owner to the single allowed App user ID and
   set the origin to the external HTTPS origin without a trailing slash.
   Inject `AGENTSCOPE_GATEWAY_SECRET` through a secret manager. Use at least
   32 random characters. Keep this value out of the UI bundle.
2. Preserve Host and Origin. Strip inbound identity and gateway headers,
   then set `X-AgentScope-Gateway` to the shared secret,
   `X-AgentScope-User` to the authorized owner and `X-AgentScope-Session`
   to a stable, opaque identifier for that authenticated site session.
   Rotate the identifier at login. Protect the gateway's own session cookie
   with Secure, HttpOnly and SameSite. Forward Set-Cookie and
   `X-AgentScope-CSRF` unchanged. Disable caching, request and response
   body logging, and session replay on the API. Allow unbuffered SSE.
3. Build the frontend with `VITE_AGENTSCOPE_GATEWAY=true` set during
   `pnpm --dir examples/web_ui/frontend build`. Serve the resulting
   `dist` at the same origin. Route HTML navigations to the SPA and API
   requests directly to the App at their original paths. For example,
   `/credential` is a UI page while `/credential/` and
   `/credential/openai-oauth/*` are API endpoints.
4. Open the connection dialog and check the site origin. Authorize in the
   new tab. If it cannot connect to the random loopback port, paste the
   complete address into the original dialog within five minutes. Cancel if
   another local application responds. The URL contains a one-time code.
   Never share it and clear the clipboard afterwards.

### Scope and disconnect

OAuth supports interactive text replies through OpenAI Responses. Queued
messages keep the connection selected when sent. No API-key fallback or
model-generated title is used for these replies. Both modes restrict the
whole App to one owner, reject WebSockets and disable the example's
asynchronous memory retrieval. Manual mode also omits the default MCP
servers and the normal tool set for OAuth turns. Isolate any other tools,
workspaces and child processes from credentials, environment secrets and
the SDK data directory. This example does not provide process isolation.

Use **Disconnect** before deleting a connection or disabling sign-in.
Signing out of the gateway leaves the ChatGPT connection in place. If
remote revocation cannot be confirmed, check [ChatGPT usage settings](https://chatgpt.com/settings/usage).

## What Next

- You can customize the service in `main.py` by adding your own MCPs, middlewares, or workspace manager implementations.

- Experience the agent service, including
    - human-in-the-loop interactions & permission system
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01vGGiBw20agWwpzmjy_!!6000000006866-2-tps-2934-1732.png" alt="Permission System" width="100%">

    - schedule tasks
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01Xi3Qw71E2haKKu4z0_!!6000000000294-2-tps-2932-1738.png" alt="Schedule Tasks" width="100%">

    - and more! (stay tuned for future updates)