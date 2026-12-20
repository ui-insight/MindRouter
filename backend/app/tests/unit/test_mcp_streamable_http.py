############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_mcp_streamable_http.py: MCP Streamable HTTP transport
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Tests for the MCP Streamable HTTP transport (POST /mcp).

Covers the three things that can silently break it: the canonical path must
not redirect, every request must be authenticated (not just the first), and
the auth contextvar must reach the tool without leaking between concurrent
requests. Also covers the removal of the legacy HTTP+SSE transport (2.9.122):
its paths answer 410 with directions, nothing of it is left to deploy, and the
docs tell clients to use Streamable HTTP.
"""

import contextlib
import os
import pathlib
import subprocess
import sys
import textwrap
from typing import Optional

import anyio
import httpx
import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette

from backend.app.api import mcp_legacy, mcp_server

PROTOCOL_VERSION = "2025-06-18"
HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
    "MCP-Protocol-Version": PROTOCOL_VERSION,
}


def _build_app(server=None, json_response: bool = True) -> Starlette:
    """Mirror the production wiring with a fresh session manager.

    A manager's run() may only be called once per instance, so each test gets
    its own rather than sharing the module-level singleton.
    """
    manager = StreamableHTTPSessionManager(
        app=server if server is not None else mcp_server.mcp._mcp_server,
        event_store=None,
        json_response=json_response,
        stateless=True,
    )
    endpoint = mcp_server.StreamableHTTPEndpoint(manager)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            yield

    # Build the route through the production factory (with the fresh endpoint
    # swapped in) so that a regression there — e.g. switching to a Mount, which
    # 307-redirects POST /mcp — fails these tests rather than passing silently.
    import unittest.mock

    with unittest.mock.patch.object(mcp_server, "streamable_endpoint", endpoint):
        route = mcp_server.streamable_http_route("/mcp")

    return Starlette(routes=[route], lifespan=lifespan)


@contextlib.asynccontextmanager
async def _client(app):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with app.router.lifespan_context(app):
            yield client


def _auth_headers(key: str = "mr2_valid") -> dict:
    return {**HEADERS, "Authorization": f"Bearer {key}"}


@pytest.fixture
def allow_all(monkeypatch):
    """Accept any key as user 1 without touching the database."""

    async def _resolve(api_key_str: Optional[str]):
        if not api_key_str:
            return None, mcp_server._MISSING_KEY_ERROR
        return {"user_id": 1, "api_key_id": 7}, None

    monkeypatch.setattr(mcp_server, "_resolve_auth", _resolve)


# --------------------------------------------------------------------------
# Canonical path
# --------------------------------------------------------------------------


async def test_post_mcp_does_not_redirect(allow_all):
    """POST /mcp must answer directly.

    A Mount would 307 to /mcp/, and clients that drop the body on a POST
    redirect fail to connect.
    """
    app = _build_app()
    async with _client(app) as client:
        resp = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert resp.status_code == 200, resp.text
    assert resp.history == []


def test_production_route_is_exact_path_with_spec_methods():
    route = mcp_server.streamable_http_route("/mcp")
    assert route.path == "/mcp"
    # DELETE is session termination in the spec; a 405 confuses clients.
    assert {"POST", "GET", "DELETE"}.issubset(route.methods)


def test_session_manager_is_stateless():
    """Stateless is what removes session affinity and keeps auth per-request."""
    assert mcp_server.streamable_session_manager.stateless is True


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------


async def test_initialize_then_tools_list_round_trip(allow_all):
    app = _build_app()
    async with _client(app) as client:
        init = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"},
                },
            },
        )
        assert init.status_code == 200, init.text

        listed = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
    assert listed.status_code == 200, listed.text
    names = [t["name"] for t in listed.json()["result"]["tools"]]
    assert "web_search" in names


async def test_sse_framing_when_json_response_disabled(allow_all):
    """The spec default returns the response as an SSE stream in the POST."""
    app = _build_app(json_response=False)
    async with _client(app) as client:
        resp = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "web_search" in resp.text


# --------------------------------------------------------------------------
# Authentication — on every request, not just the first
# --------------------------------------------------------------------------


async def test_missing_api_key_is_rejected():
    app = _build_app()
    async with _client(app) as client:
        resp = await client.post(
            "/mcp",
            headers=HEADERS,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert resp.status_code == 401
    assert "Missing API key" in resp.json()["error"]


@pytest.mark.parametrize(
    "verify_result,rejection,expected",
    [
        (None, None, "Invalid API key"),
        ("key", "Key has been revoked", "Key has been revoked"),
        ("key", "Key has expired", "Key has expired"),
    ],
)
async def test_bad_keys_are_rejected(monkeypatch, verify_result, rejection, expected):
    """Revoked/expired keys go through the same gate as the REST API."""
    from backend.app.security import api_keys

    class _Key:
        def __init__(self):
            self.id = 7
            self.user = type("U", (), {"id": 1})()

    async def _verify(db, key_str):
        return _Key() if verify_result else None

    @contextlib.asynccontextmanager
    async def _fake_db():
        yield None

    monkeypatch.setattr(api_keys, "verify_api_key", _verify)
    monkeypatch.setattr(api_keys, "api_key_rejection_reason", lambda k: rejection)
    monkeypatch.setattr(mcp_server, "get_async_db_context", _fake_db)

    app = _build_app()
    async with _client(app) as client:
        resp = await client.post(
            "/mcp",
            headers=_auth_headers("mr2_bad"),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert resp.status_code == 401
    assert expected in resp.json()["error"]


async def test_every_request_is_authenticated(monkeypatch):
    """Auth must not be connect-time-only the way the legacy SSE path is."""
    calls = []

    async def _resolve(api_key_str: Optional[str]):
        calls.append(api_key_str)
        return {"user_id": 1, "api_key_id": 7}, None

    monkeypatch.setattr(mcp_server, "_resolve_auth", _resolve)

    app = _build_app()
    async with _client(app) as client:
        for _ in range(3):
            await client.post(
                "/mcp",
                headers=_auth_headers(),
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
    assert len(calls) == 3


# --------------------------------------------------------------------------
# Auth context reaches the tool, and does not leak between requests
# --------------------------------------------------------------------------


def _probe_server():
    """A FastMCP whose tool reports the auth contextvar it observed."""
    probe = FastMCP("probe")

    @probe.tool()
    async def whoami(tag: str) -> str:
        await anyio.sleep(0.05)  # force concurrent requests to interleave
        auth = mcp_server._auth_info.get()
        return f"{tag}:{(auth or {}).get('api_key_id')}"

    return probe._mcp_server


async def _call_whoami(client, tag: str, results: dict):
    resp = await client.post(
        "/mcp",
        headers=_auth_headers(f"mr2_{tag}"),
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "whoami", "arguments": {"tag": tag}},
        },
    )
    results[tag] = resp.json()["result"]["content"][0]["text"]


async def test_auth_context_reaches_the_tool(monkeypatch):
    """stateless=True spawns the server task from the request's context."""

    async def _resolve(api_key_str: Optional[str]):
        return {"user_id": 1, "api_key_id": 99}, None

    monkeypatch.setattr(mcp_server, "_resolve_auth", _resolve)

    app = _build_app(server=_probe_server())
    results: dict = {}
    async with _client(app) as client:
        await _call_whoami(client, "solo", results)
    assert results["solo"] == "solo:99"


async def test_concurrent_requests_do_not_leak_auth(monkeypatch):
    """The regression that would bill or authorize one user as another."""

    async def _resolve(api_key_str: Optional[str]):
        tag = (api_key_str or "").replace("mr2_", "")
        # api_key_id is derived from the caller's own key
        return {"user_id": 1, "api_key_id": tag}, None

    monkeypatch.setattr(mcp_server, "_resolve_auth", _resolve)

    app = _build_app(server=_probe_server())
    results: dict = {}
    tags = ["alice", "bob", "carol", "dave"]
    async with _client(app) as client:
        async with anyio.create_task_group() as tg:
            for tag in tags:
                tg.start_soon(_call_whoami, client, tag, results)

    for tag in tags:
        assert results[tag] == f"{tag}:{tag}", results


# --------------------------------------------------------------------------
# The legacy HTTP+SSE transport was removed (2.9.122): its paths answer 410
# with directions to POST /mcp, and nothing of it is left to deploy
# --------------------------------------------------------------------------

_APP_DIR = pathlib.Path(__file__).resolve().parents[2]
_REPO = _APP_DIR.parents[1]

LEGACY_REQUESTS = [
    ("GET", "/mcp/sse"),
    ("GET", "/mcp/sse?foo=1"),
    ("POST", "/mcp/messages/?session_id=0123abcd"),
    ("POST", "/mcp/messages/"),
    ("POST", "/mcp/messages"),
    ("DELETE", "/mcp/messages/0123abcd"),
]


def _settings(monkeypatch, **overrides):
    """Settings from defaults only: no process env, no .env in the cwd."""
    from backend.app.settings import Settings

    monkeypatch.delenv("APP_BASE_URL", raising=False)
    monkeypatch.delenv("MCP_STREAMABLE_ENABLED", raising=False)
    settings = Settings(_env_file=None, **overrides)
    monkeypatch.setattr(mcp_legacy, "get_settings", lambda: settings)
    return settings


@pytest.fixture
def default_settings(monkeypatch):
    return _settings(monkeypatch)


def _build_app_with_legacy_paths(json_response: bool = True) -> Starlette:
    """The production order: the /mcp route first, then the 410 routes."""
    app = _build_app(json_response=json_response)
    app.router.routes.extend(mcp_legacy.legacy_sse_gone_routes())
    return app


@pytest.mark.parametrize("method,path", LEGACY_REQUESTS)
async def test_legacy_paths_answer_410_with_directions(method, path, default_settings):
    app = _build_app_with_legacy_paths()
    async with _client(app) as client:
        resp = await client.request(method, path, headers=HEADERS)
    assert resp.status_code == 410, resp.text
    assert resp.headers["cache-control"] == "no-store"
    body = resp.json()
    assert body["error"]["code"] == "mcp_sse_transport_removed"
    assert body["error"]["type"] == "gone"
    assert body["transport"] == "streamable-http"
    assert body["mcp_endpoint"].endswith("/mcp")
    message = body["error"]["message"]
    # Says what happened, since when, and exactly what to change.
    assert "removed" in message and mcp_legacy.LEGACY_SSE_REMOVED_IN in message
    assert '"type": "sse" to "type": "http"' in message
    assert ".../mcp/sse to .../mcp" in message
    assert "Authorization: Bearer" in message
    assert "Claude Desktop" in message


async def test_post_mcp_still_works_beside_the_410_routes(allow_all, default_settings):
    """The 410 routes must not shadow the real endpoint."""
    app = _build_app_with_legacy_paths()
    async with _client(app) as client:
        resp = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
    assert resp.status_code == 200, resp.text
    assert "web_search" in resp.text


async def test_410_names_the_caller_when_the_key_is_valid(allow_all, default_settings, monkeypatch):
    """Operators can find who is still on the old transport; keys never logged."""
    events = []

    class _Logger:
        def info(self, event, **kw):
            events.append((event, kw))

    monkeypatch.setattr(mcp_legacy, "logger", _Logger())
    app = _build_app_with_legacy_paths()
    async with _client(app) as client:
        resp = await client.get("/mcp/sse", headers=_auth_headers("mr2_secret_value"))
    assert resp.status_code == 410
    gone = [kw for event, kw in events if event == "mcp_legacy_sse_gone"]
    assert gone == [{"path": "/mcp/sse", "method": "GET", "user_id": 1}]
    assert "mr2_secret_value" not in repr(events)


async def test_410_without_a_key_or_with_a_bad_key_is_still_410(default_settings, monkeypatch):
    async def _reject(api_key_str):
        return None, "Invalid API key"

    monkeypatch.setattr(mcp_server, "_resolve_auth", _reject)
    app = _build_app_with_legacy_paths()
    async with _client(app) as client:
        no_key = await client.get("/mcp/sse")
        bad_key = await client.get("/mcp/sse", headers=_auth_headers("mr2_bad"))
    assert no_key.status_code == 410 and bad_key.status_code == 410


async def test_410_survives_an_auth_lookup_failure(default_settings, monkeypatch):
    async def _boom(api_key_str):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(mcp_server, "_resolve_auth", _boom)
    app = _build_app_with_legacy_paths()
    async with _client(app) as client:
        resp = await client.get("/mcp/sse", headers=_auth_headers())
    assert resp.status_code == 410


def test_410_points_at_this_deployments_public_address(monkeypatch):
    _settings(monkeypatch, app_base_url="https://ai.example.edu/")
    body = mcp_legacy.legacy_sse_gone_body()
    assert body["mcp_endpoint"] == "https://ai.example.edu/mcp"
    assert "https://ai.example.edu/mcp" in body["error"]["message"]

    # Neither the unset placeholder nor a blank value (what docker-compose
    # passes through ${APP_BASE_URL:-}) is advertised as a real address.
    _settings(monkeypatch)
    assert mcp_legacy.legacy_sse_gone_body()["mcp_endpoint"] == "/mcp"
    _settings(monkeypatch, app_base_url="")
    assert mcp_legacy.legacy_sse_gone_body()["mcp_endpoint"] == "/mcp"


async def test_410_says_mcp_is_off_when_it_is_disabled(monkeypatch):
    """No directions to POST /mcp when that route is not registered either."""
    _settings(monkeypatch, mcp_streamable_enabled=False)
    app = Starlette(routes=mcp_legacy.legacy_sse_gone_routes())
    async with _client(app) as client:
        resp = await client.get("/mcp/sse")
        post = await client.post("/mcp", json={})
    assert resp.status_code == 410
    body = resp.json()
    assert body["error"]["code"] == "mcp_sse_transport_removed"
    assert body["mcp_endpoint"] is None
    message = body["error"]["message"]
    assert "removed" in message and "turned off" in message
    assert '"type": "http"' not in message
    assert post.status_code == 404


def test_legacy_routes_cover_both_old_paths_and_never_mcp_itself():
    paths = {r.path for r in mcp_legacy.legacy_sse_gone_routes()}
    assert {"/mcp/sse", "/mcp/messages", "/mcp/messages/{rest:path}"} == paths
    assert "/mcp" not in paths


def test_main_registers_the_410_routes_and_no_proxy():
    """Asserted on the source: building the whole app pulls in the DB stack."""
    source = (_APP_DIR / "main.py").read_text()
    assert 'app.mount("/mcp"' not in source
    assert "mcp_proxy" not in source
    # Registered at function level (4-space indent), outside the
    # MCP_STREAMABLE_ENABLED block, so old clients always get directions.
    assert "\n    app.router.routes.extend(legacy_sse_gone_routes())\n" in source
    assert "from backend.app.api.mcp_legacy import legacy_sse_gone_routes" in source


def test_the_410_module_does_not_import_the_mcp_sdk():
    """The 410 routes are always registered, so they must not need the SDK."""
    source = (_APP_DIR / "api" / "mcp_legacy.py").read_text()
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith(("import mcp", "from mcp", "from backend.app.api.mcp_server")):
            # Only a lazy, function-level import of mcp_server is allowed.
            assert line.startswith("        from backend.app.api.mcp_server import"), line


def test_the_app_starts_when_the_mcp_sdk_cannot_be_imported(tmp_path):
    """A broken MCP SDK disables MCP; it must not stop the whole app.

    Run in a fresh interpreter (outside the repo, so no .env is read) with
    the SDK made unimportable, for both settings of the kill switch.
    """
    script = textwrap.dedent(
        """
        import os, sys
        os.environ["MCP_STREAMABLE_ENABLED"] = sys.argv[1]
        sys.modules["mcp.server.streamable_http_manager"] = None
        from backend.app.main import app
        print(sorted(r.path for r in app.router.routes
                     if getattr(r, "path", "").startswith("/mcp")))
        """
    )
    env = dict(os.environ, PYTHONPATH=str(_REPO), SECRET_KEY="x" * 48)
    env.pop("APP_BASE_URL", None)
    for enabled in ("true", "false"):
        result = subprocess.run(
            [sys.executable, "-c", script, enabled],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stderr[-3000:]
        routes = result.stdout.strip().splitlines()[-1]
        assert "'/mcp/sse'" in routes and "'/mcp'" not in routes, routes


def test_the_sse_transport_and_its_service_are_gone():
    source = (_APP_DIR / "api" / "mcp_server.py").read_text()
    assert "SseServerTransport" not in source
    assert "sse_transport =" not in source and "connect_sse" not in source
    assert not (_APP_DIR / "api" / "mcp_proxy.py").exists()
    assert not (_APP_DIR / "mcp_entrypoint.py").exists()


def test_compose_has_no_mcp_service_or_upstream_url():
    import yaml

    compose_text = (_REPO / "docker-compose.yml").read_text()
    for name in ("docker-compose.yml", "docker-compose.prod.yml"):
        services = yaml.safe_load((_REPO / name).read_text())["services"]
        assert "mcp" not in services, f"{name} still defines an mcp service"
    assert "MCP_SERVER_URL" not in compose_text
    assert "mcp_entrypoint" not in compose_text


def test_settings_no_longer_has_the_upstream_url():
    from backend.app.settings import Settings

    assert "mcp_server_url" not in Settings.model_fields
    assert "mcp_streamable_enabled" in Settings.model_fields


# --------------------------------------------------------------------------
# Documentation: clients must be told to use Streamable HTTP
# --------------------------------------------------------------------------

_DOCS = [
    _REPO / "README.md",
    _REPO / "docs" / "index.md",
    _REPO / "agentic_ai" / "README.md",
    _REPO / "agentic_ai" / "mcp" / "README.md",
    _REPO / "agentic_ai" / "mcp" / "desktop-extension" / "README.md",
    _REPO / "agentic_ai" / "skills" / "README.md",
    _REPO / "deploy" / "apache-mindrouter.conf",
    _REPO / "deploy" / "apache-mindrouter.insight.conf",
    _APP_DIR / "dashboard" / "templates" / "public" / "documentation.html",
]
_LEGACY_MARKERS = ("/mcp/sse", '"type": "sse"', "--transport sse", "/mcp/messages")


@pytest.mark.parametrize("doc", _DOCS, ids=lambda p: p.name)
def test_docs_never_present_the_sse_transport_as_available(doc):
    """Every mention of the old transport must say it was removed."""
    lines = doc.read_text().splitlines()
    for i, line in enumerate(lines):
        if any(marker in line for marker in _LEGACY_MARKERS):
            window = " ".join(lines[max(0, i - 3): i + 4]).lower()
            assert "removed" in window or "410" in window, (
                f"{doc.name}:{i + 1} mentions the legacy SSE transport without "
                f"saying it was removed: {line.strip()[:120]}"
            )


def test_documentation_page_shows_the_streamable_http_config():
    page = (_APP_DIR / "dashboard" / "templates" / "public" / "documentation.html").read_text()
    assert '"type": "http"' in page
    assert "https://mindrouter.uidaho.edu/mcp&quot;" in page or 'mindrouter.uidaho.edu/mcp"' in page
    assert "--transport http" in page
    # The architecture and service tables no longer list a separate MCP service.
    assert "MCP Server Container" not in page
    assert "<tr><td><code>mcp</code></td>" not in page


# --------------------------------------------------------------------------
# rmcp (goose / Codex) pre-initialize ``server/discover`` probe
# --------------------------------------------------------------------------


async def test_server_discover_probe_gets_correlated_json_error(allow_all):
    """rmcp 3.x opens with ``server/discover`` + a draft protocol header; the
    SDK's own 400 carries id "server-error", which rmcp cannot correlate and
    aborts on. We must answer it ourselves with a plain JSON -32601 that
    echoes the request id — and the SDK must still see nothing of it."""
    app = _build_app()
    async with _client(app) as client:
        probe = await client.post(
            "/mcp",
            headers={**_auth_headers(), "MCP-Protocol-Version": "2026-07-28"},
            json={
                "jsonrpc": "2.0",
                "id": 0,
                "method": "server/discover",
                "params": {"_meta": {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}},
            },
        )
        assert probe.status_code == 200, probe.text
        assert probe.headers["content-type"].startswith("application/json")
        assert probe.json() == {
            "jsonrpc": "2.0",
            "id": 0,
            "error": {"code": -32601, "message": "Method not found"},
        }

        # The real handshake that follows the probe must be unaffected — the
        # body replay must hand initialize/tools/list to the SDK intact.
        init = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "goose", "version": "1.50.0"},
                },
            },
        )
        assert init.status_code == 200, init.text
        listed = await client.post(
            "/mcp",
            headers=_auth_headers(),
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        )
    assert listed.status_code == 200, listed.text
    tool = next(t for t in listed.json()["result"]["tools"] if t["name"] == "web_search")
    # Codex's default approval mode prompts for un-annotated tools.
    assert tool["annotations"]["readOnlyHint"] is True


async def test_discover_probe_still_requires_a_valid_key():
    app = _build_app()
    async with _client(app) as client:
        r = await client.post(
            "/mcp",
            headers=HEADERS,
            json={"jsonrpc": "2.0", "id": 0, "method": "server/discover"},
        )
    assert r.status_code == 401


def test_discover_probe_reply_ignores_everything_else():
    assert mcp_server._discover_probe_reply(b"not json") is None
    assert mcp_server._discover_probe_reply(b"[1,2]") is None
    assert (
        mcp_server._discover_probe_reply(b'{"jsonrpc":"2.0","id":5,"method":"tools/list"}')
        is None
    )
    reply = mcp_server._discover_probe_reply(
        b'{"jsonrpc":"2.0","id":"abc","method":"server/discover"}'
    )
    assert reply["id"] == "abc" and reply["error"]["code"] == -32601
