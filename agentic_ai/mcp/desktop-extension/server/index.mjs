#!/usr/bin/env node
// MindRouter MCP bridge for Claude Desktop: stdio <-> Streamable HTTP.
//
// Claude Desktop runs local MCP servers over stdio. This script relays each
// JSON-RPC message it reads on stdin to MindRouter's MCP endpoint (POST /mcp,
// the MCP Streamable HTTP transport) and writes every JSON-RPC message in the
// reply to stdout. Each request carries the API key, so any MindRouter worker
// can answer it. No npm dependencies: it uses Node's built-in fetch.

const DEFAULT_URL = "https://mindrouter.uidaho.edu/mcp";
const API_KEY = (process.env.API_KEY || "").trim();

function log(message) {
  console.error(`[mindrouter] ${message}`);
}

// The endpoint to POST to. Extension versions before 2.0.0 stored an SSE
// address ending in /mcp/sse (MindRouter removed that transport in 2.9.122),
// so that suffix is rewritten to /mcp, and a bare host gets /mcp appended.
export function endpointUrl(raw) {
  const value = (raw || "").trim() || DEFAULT_URL;
  let url;
  try {
    url = new URL(value);
  } catch {
    return value;
  }
  let path = url.pathname.replace(/\/+$/, "");
  if (path.endsWith("/mcp/sse")) path = path.slice(0, -"/sse".length);
  if (path === "") path = "/mcp";
  url.pathname = path;
  return url.toString();
}

const ENDPOINT = endpointUrl(process.env.SERVER_URL || process.env.SSE_URL);

let protocolVersion = null; // negotiated by initialize; sent on later requests
let sessionId = null; // only if the server issues one (MindRouter does not)

function emit(message) {
  process.stdout.write(JSON.stringify(message) + "\n");
}

// Ids of the requests in a client message (a single message or a batch).
// Notifications and responses have no reply to wait for.
function requestIds(message) {
  const items = Array.isArray(message) ? message : [message];
  return items
    .filter((m) => m && typeof m === "object" && typeof m.method === "string" && "id" in m)
    .map((m) => m.id);
}

function noteProtocolVersion(message) {
  for (const m of Array.isArray(message) ? message : [message]) {
    const version = m && m.result && m.result.protocolVersion;
    if (typeof version === "string" && m.result.serverInfo) protocolVersion = version;
  }
}

// Ids answered by a server message: its JSON-RPC responses and errors.
function answeredIds(message) {
  const items = Array.isArray(message) ? message : [message];
  return items
    .filter((m) => m && typeof m === "object" && !("method" in m) && "id" in m)
    .map((m) => m.id);
}

// Relay one JSON-RPC message from the server, recording which requests it
// answered so that each request gets exactly one reply.
function emitText(text, answered) {
  let message;
  try {
    message = JSON.parse(text);
  } catch {
    log("ignoring a reply that is not JSON");
    return;
  }
  noteProtocolVersion(message);
  for (const id of answeredIds(message)) answered.add(id);
  emit(message);
}

// Answer each request with a JSON-RPC error, so Claude Desktop shows the
// problem instead of waiting for a reply that will never come.
function fail(ids, message) {
  log(message);
  for (const id of ids) {
    emit({ jsonrpc: "2.0", id, error: { code: -32000, message } });
  }
}

// Node's fetch reports every network failure as "fetch failed"; the reason
// (DNS, TLS, refused connection) is in its cause.
function networkError(e) {
  const cause = e && e.cause ? ` (${e.cause.code || e.cause.message})` : "";
  return `${e && e.message ? e.message : e}${cause}`;
}

function describeHttpError(status, bodyText) {
  let detail = bodyText.trim();
  try {
    const body = JSON.parse(bodyText);
    const error = body && body.error;
    if (typeof error === "string") detail = error;
    else if (error && typeof error.message === "string") detail = error.message;
  } catch {
    // not JSON; keep the text
  }
  detail = detail.slice(0, 500);
  if (status === 401) {
    return `MindRouter did not accept the API key (HTTP 401: ${detail}). Check the API key in the extension's settings.`;
  }
  return `MindRouter returned HTTP ${status} from ${ENDPOINT}: ${detail}`;
}

// A reply framed as Server-Sent Events: each event's data lines form one
// JSON-RPC message. Event names, ids and comments carry nothing needed here.
async function relayEventStream(body, answered) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let data = [];
  const dispatch = () => {
    if (data.length) emitText(data.join("\n"), answered);
    data = [];
  };
  const take = (line) => {
    if (line.endsWith("\r")) line = line.slice(0, -1);
    if (line === "") dispatch();
    else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      take(buffer.slice(0, newline));
      buffer = buffer.slice(newline + 1);
    }
  }
  buffer += decoder.decode();
  if (buffer) take(buffer);
  dispatch();
}

async function relay(line) {
  let message;
  try {
    message = JSON.parse(line);
  } catch {
    log("ignoring an input line that is not JSON");
    return;
  }
  const ids = requestIds(message);

  const headers = {
    "Content-Type": "application/json",
    Accept: "application/json, text/event-stream",
    Authorization: `Bearer ${API_KEY}`,
  };
  if (protocolVersion) headers["MCP-Protocol-Version"] = protocolVersion;
  if (sessionId) headers["Mcp-Session-Id"] = sessionId;

  let response;
  try {
    // Redirects are reported, not followed: following one would turn the
    // POST into a GET and, across origins (http to https), drop the API key.
    response = await fetch(ENDPOINT, { method: "POST", headers, body: line, redirect: "manual" });
  } catch (e) {
    fail(ids, `Cannot reach MindRouter at ${ENDPOINT}: ${networkError(e)}`);
    return;
  }

  const issued = response.headers.get("mcp-session-id");
  if (issued) sessionId = issued;

  // 202: the server accepted a notification or response; nothing comes back.
  if (response.status === 202 || response.status === 204) {
    if (ids.length) fail(ids, `MindRouter accepted the request (HTTP ${response.status}) but sent no reply.`);
    return;
  }

  if (response.status >= 300 && response.status < 400) {
    const location = response.headers.get("location");
    let target = location;
    try {
      target = endpointUrl(new URL(location, ENDPOINT).toString());
    } catch {
      // keep the header as it is
    }
    fail(
      ids,
      location
        ? `MindRouter redirected ${ENDPOINT} to ${location} (HTTP ${response.status}). Set the Server URL in the extension's settings to ${target}.`
        : `MindRouter answered ${ENDPOINT} with a redirect (HTTP ${response.status}). Check the Server URL in the extension's settings.`,
    );
    return;
  }

  if (!response.ok) {
    const text = await response.text().catch(() => "");
    fail(ids, describeHttpError(response.status, text));
    return;
  }

  const answered = new Set();
  const type = response.headers.get("content-type") || "";
  try {
    if (type.includes("text/event-stream")) {
      await relayEventStream(response.body, answered);
    } else {
      const text = await response.text();
      if (text.trim()) emitText(text, answered);
    }
  } catch (e) {
    // Requests already answered keep their reply; only the rest get an error.
    fail(
      ids.filter((id) => !answered.has(id)),
      `Reading MindRouter's reply failed: ${networkError(e)}`,
    );
    return;
  }
  const unanswered = ids.filter((id) => !answered.has(id));
  if (unanswered.length) {
    fail(
      unanswered,
      `MindRouter's reply (HTTP ${response.status}, ${type || "no content type"}) did not answer the request. Check the Server URL in the extension's settings: it should be MindRouter's MCP endpoint, ending in /mcp.`,
    );
  }
}

function main() {
  if (!API_KEY) {
    log("No API key configured. Set your MindRouter API key in the extension settings.");
    process.exit(1);
  }
  // A key with a space, line break or other unprintable character cannot go
  // in a header; say so rather than echo the key back in a fetch error.
  if (!/^[\x21-\x7e]+$/.test(API_KEY)) {
    log("The API key contains spaces, line breaks or other characters that a key cannot have. Paste your MindRouter API key into the extension settings again.");
    process.exit(1);
  }
  log(`relaying MCP over Streamable HTTP to ${ENDPOINT}`);

  const pending = new Set();
  const track = (promise) => {
    pending.add(promise);
    promise.finally(() => pending.delete(promise));
  };

  process.stdout.on("error", () => process.exit(0)); // Claude Desktop went away
  process.stdin.setEncoding("utf8");
  let buffer = "";
  process.stdin.on("data", (chunk) => {
    buffer += chunk;
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) track(relay(line));
    }
  });
  process.stdin.on("end", async () => {
    if (buffer.trim()) track(relay(buffer.trim()));
    // Let requests already sent finish, and their replies reach stdout (pipe
    // writes are asynchronous on macOS), before exiting.
    while (pending.size) await Promise.allSettled([...pending]);
    process.stdout.write("", () => process.exit(0));
  });
  process.on("SIGTERM", () => process.exit(0));
  process.on("SIGINT", () => process.exit(0));
}

// Run as a program, not when imported (the tests import endpointUrl).
if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("index.mjs")) {
  main();
}
