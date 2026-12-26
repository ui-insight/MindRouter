# MindRouter Agentic AI Integrations

Tools, skills, and servers that let AI coding agents and agentic systems use MindRouter's APIs. Compatible with Claude Code, ForgeCode, OpenCode, Codex, Cursor, CoWork, and other agentic tools.

## Components

| Component | Directory | Description |
|-----------|-----------|-------------|
| **Hosted MCP Server** | *(built into MindRouter)* | Streamable HTTP MCP endpoint — no local setup needed |
| **Claude Desktop Extension** | [`mcp/desktop-extension/`](mcp/desktop-extension/) | One-click install for the Claude Desktop app ([`mcp/mindrouter.mcpb`](mcp/mindrouter.mcpb)); bridges to the hosted endpoint |
| **Local MCP Server** | [`mcp/`](mcp/) | [Model Context Protocol](https://modelcontextprotocol.io/) stdio server for local use |
| **Agent Skills** | [`skills/`](skills/) | Markdown-based skill definitions for AI coding agents |

## Quick Start

### Prerequisites

- A MindRouter API key (get one from the [dashboard](https://mindrouter.uidaho.edu/dashboard/api-keys))

### Option 1: Hosted MCP Server (Recommended)

Connect directly to MindRouter's built-in MCP endpoint. No Python, no dependencies, no local processes.

Add to your MCP client config (`.mcp.json`, `.cursor/mcp.json`, etc.):

```json
{
  "mcpServers": {
    "mindrouter": {
      "type": "http",
      "url": "https://mindrouter.uidaho.edu/mcp",
      "headers": {
        "Authorization": "Bearer mr2_your_key_here"
      }
    }
  }
}
```

Or via Claude Code CLI:

```bash
claude mcp add --transport http \
  -H "Authorization: Bearer mr2_your_key_here" \
  mindrouter https://mindrouter.uidaho.edu/mcp
```

> **The legacy SSE endpoint was removed in MindRouter 2.9.122.** MindRouter now
> speaks only the MCP Streamable HTTP transport. `https://mindrouter.uidaho.edu/mcp/sse`
> returns `410 Gone`. If your client is set up with `--transport sse` or
> `"type": "sse"`, switch it to `"type": "http"` and
> `https://mindrouter.uidaho.edu/mcp`, as above. In Claude Code, run
> `claude mcp remove mindrouter` first, then the command above (with the same
> `--scope` as the old entry, if you gave it one). See [`mcp/README.md`](mcp/README.md).

### Option 2: Local MCP Server (stdio)

Run the MCP server locally. Requires Python 3.11+.

```bash
pip install "mcp[cli]" httpx
export MINDROUTER_API_KEY=mr2_your_key_here
claude mcp add mindrouter -- python3 agentic_ai/mcp/search/server.py
```

See [`mcp/README.md`](mcp/README.md) for full setup, including configuration for Cursor, CoWork, and other MCP clients.

### Option 3: Agent Skill (lightweight, no dependencies)

Skills are markdown files containing API context and instructions. Copy them into your agent's skill/command directory:

```bash
# Example: Claude Code
mkdir -p .claude/skills
cp -r agentic_ai/skills/web-search .claude/skills/

# Set your API key
export MINDROUTER_API_KEY=mr2_your_key_here
```

See [`skills/README.md`](skills/README.md) for installation with other agent tools.

## Architecture

```
User / Agent
  |
  |-- MCP tool call (HTTP)        --> POST /mcp on MindRouter (hosted) --> Search backend
  |
  |-- MCP tool call (stdio)       --> MCP Server (local)  --> MindRouter /v1/search
  |
  |-- Agent skill (markdown)      --> Agent executes curl --> MindRouter /v1/search
                                                                 |
                                                                 v
                                                           Brave Search / SearXNG
```

All paths authenticate with your MindRouter API key and deduct a small token cost from your quota per search.

## Available Tools

| Tool | Skill | MCP Tool | Hosted MCP Endpoint | REST API |
|------|-------|----------|---------------------|----------|
| **Web Search** | `web-search` | `web_search` | `POST /mcp` | `POST /v1/search` |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MINDROUTER_API_KEY` | *(required)* | Your MindRouter API key |
| `MINDROUTER_BASE_URL` | `https://mindrouter.uidaho.edu` | MindRouter instance URL (local server / skills only) |
