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

## Changing a knowledge base's chunker

During a rolling upgrade, keep `enable_chunker_updates` at its default
of `False`. Uploads and renames remain available. A PATCH that changes
an existing knowledge base's chunker returns HTTP 409.

Before enabling chunker changes for a knowledge base:

1. Route its uploads, retries, searches, chat retrieval, document and chunk
   browsing, and document and knowledge-base deletions to upgraded instances.
   Include chat processes that retrieve from the knowledge base directly.
   Drain in-flight requests on older instances.
2. Start an upgraded index worker with the target chunker registered and
   storage that supports publishing replacement indexes.
3. Set `enable_chunker_updates=True` in `create_app(...)` on the upgraded API
   instances. Only enable changes for knowledge bases covered by this routing.

MongoDB stores whose custom `insert()` writes stable `_id` values use the
top-level field `_agentscope_publication_generation` to verify rebuilt vectors.
The worker adds this field as a `filter` to the target vector search index on
first use. If operators manage the index, they can add the filter in advance.
If an online index build outlasts the worker timeout, retry the document once
the updated index is serving. The previous slot stays published until then.

When a MongoDB hook leaves gaps in the chunk indices and supplies its own
keys, the worker calls the hook again on the retained chunks at their final
indices to obtain the same keys a subsequent SDK upsert will use. The hook
must support that repeat call. The worker publishes the original hook output
under the resulting keys, including its metadata and vectors.

During a rollback, set the flag to `False` to block further changes. Keep the
upgraded routes and workers for affected knowledge bases. Disabling the flag
preserves both the configured chunker and the published collection for each
document. Older instances read only the primary collection and can serve stale
or missing chunks. Deleting a knowledge base through an older instance leaves
its private collection behind. A full rollback requires restoring consistent,
old-version-compatible knowledge-base records and indexes before sending this
traffic back to older instances.

## What Next

- You can customize the service in `main.py` by adding your own MCPs, middlewares, or workspace manager implementations.

- Experience the agent service, including
    - human-in-the-loop interactions & permission system
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01vGGiBw20agWwpzmjy_!!6000000006866-2-tps-2934-1732.png" alt="Permission System" width="100%">

    - schedule tasks
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01Xi3Qw71E2haKKu4z0_!!6000000000294-2-tps-2932-1738.png" alt="Schedule Tasks" width="100%">

    - and more! (stay tuned for future updates)