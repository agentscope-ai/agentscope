# AgentScope agent plugin

Skills that teach coding agents how to install AgentScope, compose agents with
tools and chat models, and use MCP clients plus the service MCP/Skill hubs.
Primary entry for agent-agnostic installs:
[`.agents/plugins/marketplace.json`](../../.agents/plugins/marketplace.json).

```sh
# Agents that read .agents/plugins
# add this repo as a marketplace, then install agentscope@agentscope

# Codex
codex plugin marketplace add agentscope-ai/agentscope
codex plugin add agentscope@agentscope

# Claude Code
claude plugin marketplace add agentscope-ai/agentscope
claude plugin install agentscope@agentscope
```

Docs: https://docs.agentscope.io/
