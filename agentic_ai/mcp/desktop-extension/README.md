# MindRouter Desktop Extension

Claude Desktop extension (`.mcpb`) that connects Claude to MindRouter's hosted MCP server.

## Install

1. Download [`mindrouter.mcpb`](../mindrouter.mcpb)
2. Double-click the file (or drag it into Claude Desktop)
3. Enter your MindRouter API key when prompted

Generate an API key at [mindrouter.uidaho.edu](https://mindrouter.uidaho.edu) under **API Keys**.

### Upgrading from version 1.x

Versions before 2.0.0 connected through MindRouter's legacy HTTP+SSE endpoint
(`/mcp/sse`), which was removed in MindRouter 2.9.122 (it now returns
`410 Gone`), so they no longer connect: Claude Desktop shows MindRouter as
failed or disconnected, and the extension's log shows
`SSE connect failed: 410`. Version 1.x cannot show the server's directions
and does not update itself. Download `mindrouter.mcpb` again and
install it over the old one, entering your API key again if asked. A saved
server URL ending in `/mcp/sse` is converted to `/mcp` automatically.

## What it does

Bridges Claude Desktop to MindRouter's hosted MCP endpoint, `POST /mcp`, which
uses the MCP Streamable HTTP transport. Provides access to MindRouter tools
(e.g., `web_search`) without any local dependencies beyond Claude Desktop itself.

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| **API Key** | *(required)* | Your MindRouter API key (`mr2_...`) |
| **Server URL** | `https://mindrouter.uidaho.edu/mcp` | MindRouter's MCP endpoint. Change it only if you run your own MindRouter instance. |

MCP clients that speak Streamable HTTP themselves (Claude Code, Cursor and
others) do not need this extension: point them at the same URL with
`"type": "http"`. See [`../README.md`](../README.md).

## Rebuilding

From this directory:

```bash
rm -f ../mindrouter.mcpb
zip -X -r ../mindrouter.mcpb manifest.json server/ -x '*.DS_Store'
```

Bump `version` in `manifest.json` when the bridge changes. A unit test
(`backend/app/tests/unit/test_mcp_desktop_extension.py`) fails if the
`.mcpb` does not match these source files, and runs the bridge end to end
against a local server when Node.js is installed.

## How it works

The extension runs a small Node.js script (`server/index.mjs`) that:
1. Reads JSON-RPC messages from Claude Desktop on stdin
2. POSTs each one to MindRouter's `/mcp` endpoint with your API key
   (Streamable HTTP; each request stands alone, so any MindRouter worker can
   answer it)
3. Writes the reply, whether a plain JSON body or an SSE-framed stream, back
   to Claude Desktop on stdout
4. Turns an HTTP error (for example a rejected API key) into a JSON-RPC error
   that Claude Desktop shows, instead of leaving the request unanswered

No npm dependencies: it uses Node.js's built-in `fetch`. Claude Desktop
provides the Node.js runtime.
