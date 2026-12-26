############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_mcp_desktop_extension.py: Claude Desktop extension (.mcpb)
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Tests for the Claude Desktop extension in agentic_ai/mcp/.

The extension is a stdio bridge that Claude Desktop runs locally. Since
2.9.122 it speaks the MCP Streamable HTTP transport (POST /mcp); the legacy
SSE transport it used before was removed from the server.

The end-to-end tests run the real bridge under Node against a real HTTP
server (uvicorn) serving the production MCP endpoint, so they exercise the
actual wire format in both response framings. They are skipped when Node is
not installed.
"""

import contextlib
import json
import os
import pathlib
import select
import shutil
import socket
import subprocess
import threading
import time
import zipfile

import pytest
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette

from backend.app.api import mcp_legacy, mcp_server

_REPO = pathlib.Path(__file__).resolve().parents[4]
_EXT = _REPO / "agentic_ai" / "mcp" / "desktop-extension"
_BRIDGE = _EXT / "server" / "index.mjs"
_MANIFEST = _EXT / "manifest.json"
_PACKAGE = _REPO / "agentic_ai" / "mcp" / "mindrouter.mcpb"

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js is not installed")

GOOD_KEY = "mr2_desktop_test_key"


# --------------------------------------------------------------------------
# The package and manifest
# --------------------------------------------------------------------------


def test_package_matches_the_source():
    """mindrouter.mcpb must be rebuilt whenever the extension changes."""
    with zipfile.ZipFile(_PACKAGE) as z:
        names = set(z.namelist())
        assert {"manifest.json", "server/index.mjs"} <= names
        assert z.read("manifest.json") == _MANIFEST.read_bytes()
        assert z.read("server/index.mjs") == _BRIDGE.read_bytes()
        stray = [n for n in names if n.endswith(".DS_Store") or "__MACOSX" in n]
        assert not stray, stray


def test_manifest_points_at_the_streamable_http_endpoint():
    manifest = json.loads(_MANIFEST.read_text())
    major = int(manifest["version"].split(".")[0])
    assert major >= 2, "the transport change needs a major version bump"
    server_url = manifest["user_config"]["server_url"]
    assert server_url["default"] == "https://mindrouter.uidaho.edu/mcp"
    env = manifest["server"]["mcp_config"]["env"]
    assert env["SERVER_URL"] == "${user_config.server_url}"
    assert env["API_KEY"] == "${user_config.api_key}"
    assert "SSE_URL" not in env


def test_bridge_only_posts():
    """The bridge must not open the removed SSE stream (a GET)."""
    source = _BRIDGE.read_text()
    assert 'method: "POST"' in source
    assert "text/event-stream" in source  # it still reads SSE-framed replies
    assert 'Accept: "application/json, text/event-stream"' in source
    assert "getReader" in source
    assert 'method: "GET"' not in source


# --------------------------------------------------------------------------
# End to end: the real bridge against a real server
# --------------------------------------------------------------------------


def _app(json_response: bool) -> Starlette:
    manager = StreamableHTTPSessionManager(
        app=mcp_server.mcp._mcp_server,
        event_store=None,
        json_response=json_response,
        stateless=True,
    )
    endpoint = mcp_server.StreamableHTTPEndpoint(manager)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            yield

    import unittest.mock

    with unittest.mock.patch.object(mcp_server, "streamable_endpoint", endpoint):
        route = mcp_server.streamable_http_route("/mcp")
    return Starlette(routes=[route, *mcp_legacy.legacy_sse_gone_routes()], lifespan=lifespan)


@contextlib.contextmanager
def _serve(app):
    import uvicorn

    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("test server did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def fake_auth(monkeypatch):
    """GOOD_KEY is user 1; anything else is rejected like a bad key."""

    async def _resolve(api_key_str: str | None):
        if not api_key_str:
            return None, mcp_server._MISSING_KEY_ERROR
        if api_key_str != GOOD_KEY:
            return None, "Invalid API key"
        return {"user_id": 1, "api_key_id": 7}, None

    monkeypatch.setattr(mcp_server, "_resolve_auth", _resolve)


def _bridge_env(server_url: str, api_key: str) -> dict:
    return {"PATH": os.environ.get("PATH", ""), "API_KEY": api_key, "SERVER_URL": server_url}


def _run_bridge_lines(server_url: str, api_key: str, messages: list, timeout: int = 30):
    """Write every message at once, close stdin; return every stdout message."""
    stdin = "".join(json.dumps(m) + "\n" for m in messages)
    proc = subprocess.run(
        [NODE, str(_BRIDGE)],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_bridge_env(server_url, api_key),
    )
    return proc, [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def _run_bridge(server_url: str, api_key: str, messages: list, timeout: int = 30):
    proc, replies = _run_bridge_lines(server_url, api_key, messages, timeout)
    return proc, {r.get("id"): r for r in replies}


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "claude-ai", "version": "0.1.0"},
    },
}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
TOOLS_LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


@needs_node
@pytest.mark.parametrize("json_response", [True, False], ids=["json", "sse-framed"])
def test_bridge_handshake_and_tools_list(fake_auth, json_response):
    with _serve(_app(json_response)) as base:
        proc, replies = _run_bridge(f"{base}/mcp", GOOD_KEY, [INITIALIZE, INITIALIZED, TOOLS_LIST])
    assert proc.returncode == 0, proc.stderr
    assert replies[1]["result"]["serverInfo"]["name"] == "mindrouter"
    assert replies[1]["result"]["protocolVersion"]
    tools = [t["name"] for t in replies[2]["result"]["tools"]]
    assert tools == ["web_search"]
    # The notification gets no reply, and nothing else comes back.
    assert set(replies) == {1, 2}
    assert GOOD_KEY not in proc.stderr


@needs_node
def test_bridge_rewrites_an_old_sse_address(fake_auth):
    """Users upgrading from 1.x may have /mcp/sse saved in their settings."""
    with _serve(_app(True)) as base:
        proc, replies = _run_bridge(f"{base}/mcp/sse", GOOD_KEY, [INITIALIZE, TOOLS_LIST])
    assert proc.returncode == 0, proc.stderr
    assert "web_search" in json.dumps(replies[2])
    assert f"{base}/mcp" in proc.stderr and "/mcp/sse" not in proc.stderr


@needs_node
def test_bridge_turns_a_rejected_key_into_a_jsonrpc_error(fake_auth):
    with _serve(_app(True)) as base:
        proc, replies = _run_bridge(f"{base}/mcp", "mr2_wrong", [INITIALIZE])
    error = replies[1]["error"]
    assert "401" in error["message"] and "API key" in error["message"]
    assert "Invalid API key" in error["message"]


@needs_node
def test_bridge_reports_an_unreachable_server():
    # A port nothing listens on: bind, read the port, close.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc, replies = _run_bridge(f"http://127.0.0.1:{port}/mcp", GOOD_KEY, [INITIALIZE])
    message = replies[1]["error"]["message"]
    assert "Cannot reach MindRouter" in message
    assert "ECONNREFUSED" in message  # the cause, not just "fetch failed"


@needs_node
def test_bridge_exits_without_an_api_key():
    proc = subprocess.run(
        [NODE, str(_BRIDGE)],
        input="",
        capture_output=True,
        text=True,
        timeout=15,
        env={"PATH": os.environ.get("PATH", ""), "SERVER_URL": "http://127.0.0.1:9/mcp"},
    )
    assert proc.returncode == 1
    assert "No API key configured" in proc.stderr


@needs_node
@pytest.mark.parametrize(
    "configured,expected",
    [
        ("", "https://mindrouter.uidaho.edu/mcp"),
        ("https://mindrouter.uidaho.edu/mcp/sse", "https://mindrouter.uidaho.edu/mcp"),
        ("https://mindrouter.uidaho.edu/mcp/sse/", "https://mindrouter.uidaho.edu/mcp"),
        ("https://mindrouter.uidaho.edu/mcp", "https://mindrouter.uidaho.edu/mcp"),
        ("https://ai.example.edu", "https://ai.example.edu/mcp"),
        ("https://ai.example.edu/gateway/mcp/sse", "https://ai.example.edu/gateway/mcp"),
    ],
)
def test_endpoint_url_normalization(configured, expected):
    script = (
        f"import {{ endpointUrl }} from {json.dumps(_BRIDGE.as_uri())};"
        f"process.stdout.write(endpointUrl({json.dumps(configured)}));"
    )
    proc = subprocess.run(
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=15,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == expected


# --------------------------------------------------------------------------
# Sequential use, as Claude Desktop drives it: the negotiated protocol
# version is sent on every request after initialize
# --------------------------------------------------------------------------


def _readline(proc, timeout: float = 20) -> dict:
    ready, _, _ = select.select([proc.stdout], [], [], timeout)
    assert ready, "the bridge sent no reply in time"
    line = proc.stdout.readline()
    assert line, "the bridge closed stdout"
    return json.loads(line)


@needs_node
def test_bridge_sends_the_negotiated_protocol_version(fake_auth):
    seen = []
    inner = _app(json_response=False)

    async def recorder(scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST":
            seen.append({k.decode().lower(): v.decode() for k, v in scope["headers"]})
        await inner(scope, receive, send)

    with _serve(recorder) as base:
        proc = subprocess.Popen(
            [NODE, str(_BRIDGE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_bridge_env(f"{base}/mcp", GOOD_KEY),
        )
        try:
            proc.stdin.write(json.dumps(INITIALIZE) + "\n")
            proc.stdin.flush()
            init = _readline(proc)
            proc.stdin.write(json.dumps(INITIALIZED) + "\n" + json.dumps(TOOLS_LIST) + "\n")
            proc.stdin.flush()
            tools = _readline(proc)
            proc.stdin.close()
            assert proc.wait(timeout=20) == 0
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.stderr.close()

    version = init["result"]["protocolVersion"]
    assert tools["id"] == 2 and "web_search" in json.dumps(tools)
    assert len(seen) == 3
    assert "mcp-protocol-version" not in seen[0]  # initialize negotiates it
    assert [h.get("mcp-protocol-version") for h in seen[1:]] == [version, version]
    assert all(h["authorization"] == f"Bearer {GOOD_KEY}" for h in seen)
    assert all(h["accept"] == "application/json, text/event-stream" for h in seen)


# --------------------------------------------------------------------------
# Every request gets exactly one reply, whatever the server does
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _raw_server(respond):
    """A bare HTTP server; respond(handler) writes each POST's raw response."""
    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length", 0)))
            try:
                respond(self)
            except OSError:
                pass  # a case that drops the connection on purpose

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/mcp"
    finally:
        server.shutdown()
        server.server_close()


def _send(h, status, body=b"", content_type="application/json", **headers):
    h.send_response(status)
    h.send_header("Content-Type", content_type)
    h.send_header("Content-Length", str(len(body)))
    for name, value in headers.items():
        h.send_header(name.replace("_", "-"), value)
    h.end_headers()
    h.wfile.write(body)


def _sse_event(message: dict) -> bytes:
    return f"event: message\ndata: {json.dumps(message)}\n\n".encode()


RESULT_1 = {"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
NOTE = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x"}}


def _html_page(h):
    _send(h, 200, b"<html><body>Blocked by policy</body></html>", "text/html")


def _sse_without_the_response(h):
    # A notification, then the stream ends cleanly without the response.
    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream")
    h.send_header("Connection", "close")
    h.end_headers()
    h.wfile.write(_sse_event(NOTE))
    h.close_connection = True


def _sse_reply_then_drop(h):
    # The response arrives, then the connection drops mid-body (chunked, no
    # terminating chunk): the request is already answered.
    h.send_response(200)
    h.send_header("Content-Type", "text/event-stream")
    h.send_header("Transfer-Encoding", "chunked")
    h.end_headers()
    event = _sse_event(RESULT_1)
    h.wfile.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
    h.wfile.flush()
    time.sleep(0.2)
    h.close_connection = True
    h.connection.shutdown(socket.SHUT_RDWR)


def _accepted_without_reply(h):
    _send(h, 202)


def _redirect_to_https(h):
    _send(h, 301, b"", "text/plain", Location="https://mindrouter.example.edu/mcp")


@needs_node
@pytest.mark.parametrize(
    "respond,kind,expect",
    [
        (_html_page, "error", "did not answer the request"),
        (_sse_without_the_response, "error", "did not answer the request"),
        (_sse_reply_then_drop, "result", None),
        (_accepted_without_reply, "error", "sent no reply"),
        (_redirect_to_https, "error", "Set the Server URL in the extension's settings to https://mindrouter.example.edu/mcp"),
    ],
    ids=["html-200", "sse-ends-early", "sse-drops-after-reply", "202-for-a-request", "redirect"],
)
def test_each_request_gets_exactly_one_reply(respond, kind, expect):
    with _raw_server(respond) as url:
        proc, lines = _run_bridge_lines(url, GOOD_KEY, [INITIALIZE])
    assert proc.returncode == 0, proc.stderr
    for_request = [m for m in lines if m.get("id") == 1]
    assert len(for_request) == 1, lines
    assert kind in for_request[0], for_request[0]
    if expect:
        assert expect in for_request[0]["error"]["message"]
    if respond is _sse_without_the_response:
        assert NOTE in lines  # what the server did send is still relayed
    assert GOOD_KEY not in proc.stdout + proc.stderr


@needs_node
def test_a_large_reply_is_not_cut_off_when_stdin_ends():
    """Exiting right after the last write truncated replies at 64 KiB on macOS."""
    big = {"jsonrpc": "2.0", "id": 1, "result": {"blob": "x" * 300_000}}
    with _raw_server(lambda h: _send(h, 200, json.dumps(big).encode())) as url:
        proc, replies = _run_bridge(url, GOOD_KEY, [INITIALIZE])
    assert proc.returncode == 0, proc.stderr
    assert replies[1] == big


@needs_node
def test_bridge_refuses_a_key_with_unprintable_characters():
    proc = subprocess.run(
        [NODE, str(_BRIDGE)],
        input=json.dumps(INITIALIZE) + "\n",
        capture_output=True,
        text=True,
        timeout=15,
        env=_bridge_env("http://127.0.0.1:9/mcp", "mr2_first\nsecond"),
    )
    assert proc.returncode == 1
    assert "characters that a key cannot have" in proc.stderr
    assert "mr2_first" not in proc.stderr + proc.stdout
