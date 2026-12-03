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
of `False`. An upgraded API returns HTTP 409 for a PATCH that changes an
existing knowledge base's chunker while this flag is disabled.

Switch API traffic for each knowledge base in the following order.

1. Hold knowledge-base DELETE requests and route all other writes to the
   upgraded API instances. Include name and description edits, chunker changes,
   uploads, retries, and document deletions.
2. Let in-flight writes on older API instances finish, then route knowledge-base
   DELETE requests to the upgraded instances. This ordering applies even with
   chunker updates disabled. An older API handling a rename or description edit
   can overwrite the deletion marker after the vector collection has been removed.
3. To enable chunker changes, start an upgraded index worker with the target
   chunker registered and a storage backend that supports fenced reindex leases
   and status updates. Then set `enable_chunker_updates=True` on the upgraded API.

Reindexing replaces each document in its existing collection under the same
document ID. File parsing, chunking, and the built-in embedding step finish
before the worker deletes old chunks. A failure during preparation leaves
the previous chunks searchable. A custom `insert_document()` hook runs in
the replacement window and can perform its own embedding there.

Once replacement starts, searches and chunk browsing may return no chunks
or a partial result for that document. An `error` status records a failed
attempt. The stored chunk count describes the last successful write.
The source file is retained, and retry clears the document's current vectors
before writing the complete result again.

When a MongoDB store hook supplies custom keys and leaves gaps in chunk
indices, the worker invokes the store hook again with the final positions.
The hook must accept those retained chunks so subsequent SDK upserts can
address the same records.

During rollback, disable chunker changes first and let upgraded workers drain
protected tasks. Complete any interrupted knowledge-base deletions on the
upgraded API before routing writes back to older instances. Keep uploads
for changed knowledge bases on instances with
their configured chunkers registered.

## What Next

- You can customize the service in `main.py` by adding your own MCPs, middlewares, or workspace manager implementations.

- Experience the agent service, including
    - human-in-the-loop interactions & permission system
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01vGGiBw20agWwpzmjy_!!6000000006866-2-tps-2934-1732.png" alt="Permission System" width="100%">

    - schedule tasks
<img src="https://gw.alicdn.com/imgextra/i1/O1CN01Xi3Qw71E2haKKu4z0_!!6000000000294-2-tps-2932-1738.png" alt="Schedule Tasks" width="100%">

    - and more! (stay tuned for future updates)