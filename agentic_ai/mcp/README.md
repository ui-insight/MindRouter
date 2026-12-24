# MindRouter MCP Servers

[Model Context Protocol (MCP)](https://modelcontextprotocol.io/) servers that expose MindRouter APIs as tools for agentic systems like Claude Code, CoWork, Cursor, and other MCP-compatible clients.

## Connection Options

### Hosted Server (Recommended)

MindRouter hosts a built-in MCP server — no local Python, no dependencies, no processes to manage. Just configure your MCP client:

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

This is the **Streamable HTTP** transport (MCP spec 2025-03-26, refined
2025-06-18) — a single endpoint that current MCP clients speak natively.

Each request carries your API key and needs nothing from an earlier request,
so any MindRouter worker can answer it.

Or add it with the Claude Code CLI:

```bash
claude mcp add --transport http \
  -H "Authorization: Bearer mr2_your_key_here" \
  mindrouter https://mindrouter.uidaho.edu/mcp
```

Or in Codex (CLI or desktop app), which reads the key from an environment
variable (export `MINDROUTER_API_KEY=mr2_your_key_here` before starting Codex):

```bash
codex mcp add mindrouter --url https://mindrouter.uidaho.edu/mcp \
  --bearer-token-env-var MINDROUTER_API_KEY
```

That writes this to `~/.codex/config.toml`:

```toml
[mcp_servers.mindrouter]
url = "https://mindrouter.uidaho.edu/mcp"
bearer_token_env_var = "MINDROUTER_API_KEY"
```

Client authors: POST each JSON-RPC message to `/mcp` with
`Accept: application/json, text/event-stream` (other values get `406`) and the
API key on every request. The server is stateless: it issues no
`Mcp-Session-Id` and sends no server-initiated messages.

#### The legacy SSE endpoint was removed (2.9.122)

MindRouter no longer serves the older HTTP+SSE transport (spec 2024-11-05).
Requests to `https://mindrouter.uidaho.edu/mcp/sse` and `/mcp/messages/` return
`410 Gone` with a message that says what to change.

If your client still has the removed configuration:

```json
"type": "sse", "url": "https://mindrouter.uidaho.edu/mcp/sse"
```

change it to `"type": "http"` and `"url": "https://mindrouter.uidaho.edu/mcp"`,
keeping the same `Authorization` header. In Claude Code, run
`claude mcp remove mindrouter` and add it again with the command above (with
the same `--scope` as the old entry, if you gave it one). A
client that cannot speak Streamable HTTP can use the local stdio server below.

### Claude Desktop Extension

For the Claude Desktop app, install [`mindrouter.mcpb`](mindrouter.mcpb): a
one-click extension that bridges Claude Desktop to the hosted endpoint. See
[`desktop-extension/README.md`](desktop-extension/README.md). Versions before
2.0.0 used the removed SSE endpoint and no longer connect; install the current
file over the old one.

### Local stdio Server

Run a local MCP server that forwards requests to MindRouter over HTTPS. Use this if you prefer self-hosted tooling.

#### 1. Install dependencies

```bash
pip install "mcp[cli]" httpx
```

#### 2. Configure your API key

Get a MindRouter API key from the [dashboard](https://mindrouter.uidaho.edu/dashboard/api-keys).

```bash
export MINDROUTER_API_KEY=mr2_your_key_here
```

#### 3. Add to your MCP client

```bash
claude mcp add mindrouter -- python3 /path/to/agentic_ai/mcp/search/server.py
```

Or add to your project's `.mcp.json`:

```json
{
  "mcpServers": {
    "mindrouter": {
      "command": "python3",
      "args": ["/path/to/agentic_ai/mcp/search/server.py"],
      "env": {
        "MINDROUTER_API_KEY": "mr2_your_key_here",
        "MINDROUTER_BASE_URL": "https://mindrouter.uidaho.edu"
      }
    }
  }
}
```

#### 4. Verify

Inside Claude Code, run `/mcp` to confirm the server is connected and the `web_search` tool is available.

## Available Tools

| Tool | MCP Name | Description |
|------|----------|-------------|
| **Web Search** | `web_search` | Search the web via MindRouter (Brave Search / SearXNG) |

## Environment Variables (Local Server Only)

| Variable | Default | Description |
|----------|---------|-------------|
| `MINDROUTER_API_KEY` | *(required)* | Your MindRouter API key |
| `MINDROUTER_BASE_URL` | `https://mindrouter.uidaho.edu` | MindRouter instance URL |

## Architecture

```
Agent (Claude Code, CoWork, Cursor, etc.)
  ├── Streamable HTTP   ──► POST /mcp on MindRouter (hosted) ──► Search backend
  ├── Desktop extension ──► stdio bridge (.mcpb) ──► POST /mcp on MindRouter
  └── stdio transport   ──► MCP Server (local) ──► HTTPS ──► MindRouter /v1/search
```
