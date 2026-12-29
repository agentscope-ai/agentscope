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
- [optional] Floo API key in `FLOO_KEY` (for the `floo` MCP, which gives agents tools to build and run production web apps on [Floo](https://getfloo.com/docs/guides/mcp): hosting, Postgres, auth, scheduled jobs and storage)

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

Start the agent service. It listens on `127.0.0.1:8000` by default, even
when the optional ChatGPT dependencies are missing. For other deployment
options, see [Optional ChatGPT sign-in](#optional-chatgpt-sign-in).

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

Open `http://localhost:5173`, enter `http://127.0.0.1:8000` as the API
endpoint and choose a username. Existing `http://localhost:8000` settings
also work. For the local example, choose a username that can be sent in
the HTTP header, such as `alice_1`.

<img src="https://gw.alicdn.com/imgextra/i2/O1CN01Phmg1G1brIVC8WXyU_!!6000000003518-2-tps-2938-1736.png" alt="Web UI Screenshot" width="100%">

## Optional model sign-in

The example enables local sign-in by default when the optional dependencies
are installed. Both modes require one App worker and
`agentscope[model-openai-oauth]`. Install the extras from this checkout.
Keep Redis private. The SDK stores encrypted credentials under the service
account's AgentScope configuration directory. Use an OS keyring and keep
the service account and installation ID stable across restarts.

### Providers

The existing `AGENTSCOPE_OPENAI_OAUTH_*` settings apply to all model sign-ins.
Choose a connection under **Credentials**. Use a separate connection per
account and check the selected account when reconnecting an existing chat.

- **ChatGPT OAuth** uses the ChatGPT plan through the Responses API.
- **OpenRouter OAuth** uses [PKCE](https://openrouter.ai/docs/guides/overview/auth/oauth)
  to create an encrypted local copy of a user-managed API key. Requests
  consume OpenRouter credits. Set any desired spending and expiry limits
  on the consent page. After disconnecting, revoke the key in
  [OpenRouter settings](https://openrouter.ai/settings/keys). Reconnecting
  creates a new connection because AgentScope cannot verify that the new
  key belongs to the same account. Select a model again in each existing
  chat. Queued messages keep their original connection. In the Python SDK,
  pass a fresh profile name to `OpenRouterOAuthCredential.login(profile=...)`
  for each new grant, even after logout.
- **Hugging Face OAuth** appears when the server has
  `AGENTSCOPE_HF_CLIENT_ID`. Register a [public OAuth app](https://huggingface.co/docs/hub/en/oauth)
  with no client secret, the redirect URI `http://127.0.0.1/auth/callback`
  and the scopes `openid profile inference-api`. The browser uses a dynamic
  loopback port. Set the public client ID before starting the service.
  Inference Providers usage is billed to the authorized account.

OpenRouter and Hugging Face use Chat Completions. The catalog can include
models with different tool support and pricing. Choose a tool-capable chat
model for an agent that calls tools.

### Desktop

Follow the quickstart above. ChatGPT and OpenRouter need no additional
environment variables in desktop mode.
Open **Credentials → Add Credential** and choose an OAuth provider.
Complete sign-in in the system browser within three minutes. Select a
model under that connection in a personal chat. Available models depend
on the account.

Change the username in **Settings** to switch profiles across tabs without
restarting the service. Each profile has its own sessions and connections.
Sign in separately for each profile. Switching preserves existing connections.
Pending authorizations finish under the username that started them.

**Only use local profiles on one trusted desktop.** Anyone who can access
the service can enter the same username. Local processes can supply the
same headers as the UI. Use the authenticated gateway for remote access.

- The allowed UI origin defaults to `http://localhost:5173`. Set
  `AGENTSCOPE_OPENAI_OAUTH_ORIGIN` to the exact loopback origin when using
  a different host or port, such as `http://127.0.0.1:5173`.
- Local clients can read ordinary endpoints such as `/health` using
  `X-User-ID` without an Origin header. OAuth endpoints and writes require
  the configured Origin. Requests from other origins remain blocked.
- With no mode set, missing optional dependencies leave API keys available
  on loopback. Explicit `AGENTSCOPE_OPENAI_OAUTH_MODE=local_browser`
  requires those dependencies.
- `AGENTSCOPE_OPENAI_OAUTH_MODE=disabled` restores the original example
  without sign-in, including its **all-interfaces** listener and unrestricted
  CORS. Keep the service isolated. The SDK's `create_app()` still defaults
  to disabled. SDK callers can restrict sign-in to a fixed owner.

### Experimental manual callback

Use only for controlled testing on a single-owner server. This flow relies
on the browser retaining the full URL after a failed loopback navigation.
Cross-device sign-in and container persistence still require validation.

1. Put the entire site behind an authenticated HTTPS gateway. Keep the
   backend on loopback, unreachable by browsers. Set
   `AGENTSCOPE_OPENAI_OAUTH_MODE=manual_callback`,
   `AGENTSCOPE_OPENAI_OAUTH_OWNER` to the single allowed App user ID and
   `AGENTSCOPE_OPENAI_OAUTH_ORIGIN` to the external HTTPS origin without a
   trailing slash.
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

OAuth supports interactive text replies in personal chats. Queued
messages keep the connection selected when sent. No API-key fallback or
model-generated title is used for these replies. Only turns using OAuth
skip the example's asynchronous memory retrieval. API-key turns keep
retrieval enabled, even when sign-in is available. Local profiles allow signed
realtime ASR connections for ordinary credentials. Manual mode rejects
WebSockets, restricts the App to one owner and omits the default MCP
servers and the normal tool set for OAuth turns. Isolate any other tools,
workspaces and child processes from credentials, environment secrets and
the SDK data directory. This example does not provide process isolation.

Use **Disconnect** before deleting a connection or disabling sign-in.
Signing out of the gateway leaves model connections in place. If ChatGPT
remote revocation cannot be confirmed, check [ChatGPT usage settings](https://chatgpt.com/settings/usage).

## What Next

- You can customize the service in `main.py` by adding your own MCPs, middlewares, or workspace manager implementations.

- Experience the agent service, including
    - human-in-the-loop interactions & permission system
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01vGGiBw20agWwpzmjy_!!6000000006866-2-tps-2934-1732.png" alt="Permission System" width="100%">

    - schedule tasks
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01Xi3Qw71E2haKKu4z0_!!6000000000294-2-tps-2932-1738.png" alt="Schedule Tasks" width="100%">

    - and more! (stay tuned for future updates)
