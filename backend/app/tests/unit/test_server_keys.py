"""The key MindRouter shows to its inference servers (2.9.146).

core/server_keys.py decides which address gets which key, and every client for
our own servers sends it. services/server_key_check.py asks a server whether it
accepts a key. The servers here answer like one with the gate of
docs/server-keys.md in front of it.
"""

import ast
import asyncio
import inspect
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.requests import Request

from backend.app.api import admin_api
from backend.app.core import server_answers, server_keys
from backend.app.core.server_keys import HEADER, ServerKeys, ServerRefused
from backend.app.core.telemetry import registry as registry_mod
from backend.app.core.telemetry.adapters.ollama import OllamaAdapter
from backend.app.core.telemetry.adapters.vllm import VLLMAdapter
from backend.app.core.text_stream import raise_for_stream_error
from backend.app.dashboard import routes
from backend.app.db import crud
from backend.app.db.models import BackendEngine, BackendStatus, Base, Node, NodeStatus
from backend.app.services import inference, mesh_worker_client, server_key_check, video_worker_client
from backend.app.services.decisions import DecisionBackendError, vllm_logprobs
from backend.app.services.decisions.schema import BooleanQuestion, DecisionRequest
from backend.app.tests.unit.test_single_backend_breaker import JOB, REQUEST, _service, _status_error

APP = Path(__file__).resolve().parents[2]
KEY, NEW, SIDECAR = "k" * 40, "n" * 40, "sidecar-key-of-its-own"


def node(id=1, key=KEY, sidecar_url=None, sidecar_key=None, **more):
    return NS(id=id, name=f"gpu-{id}", hostname=None, server_key=key, sidecar_url=sidecar_url, sidecar_key=sidecar_key,
              status=NodeStatus.ONLINE, gpu_count=1, driver_version=None, cuda_version=None, sidecar_version=None, **more)


def backend(id, url, node_id=1, engine=BackendEngine.VLLM):
    return NS(id=id, name=f"model-{id}", url=url, node_id=node_id, engine=engine, gpu_indices=None,
              status=BackendStatus.HEALTHY, version=None)


def keys(nodes, backends=()):
    table = ServerKeys()
    table.replace(nodes, backends)
    return table


@pytest.fixture(autouse=True)
def table():
    yield server_keys.table
    server_keys.table.replace([], [])


# -- which address gets a key --------------------------------------------------


def test_the_servers_of_a_node_get_its_key():
    table = keys([node(1, sidecar_url="https://gpu-1:8007"), node(2, NEW)],
                 [backend(1, "https://gpu-1:8001"), backend(2, "https://gpu-2:8001/", 2), backend(3, "https://Alone:1", None)])
    for url, key in {
        "https://gpu-1:8001/v1/models": KEY, "https://GPU-1.:8001": KEY, "https://gpu-1:8007/gpu-info": KEY,
        "https://gpu-2:8001/v1": NEW,
        "https://gpu-1:9999/scan": KEY,             # a service known only by an address in the settings
        "https://alone:1/": None, "https://elsewhere:8001/": None, "https://gpu-1.example.org:8001/": None,
        "http://gpu-1:8001/": None, "": None, None: None, "no address": None, "https://[": None,
    }.items():
        assert table.get(url) == key, url
    assert str(KEY) not in repr(table)


@pytest.mark.parametrize("url,sent", [
    ("http://gpu-1:8001", False), ("http://localhost:8001", True), ("http://127.0.0.1:8001", True),
    ("http://[::1]:8001", True), ("https://gpu-1", True), ("http://localhost.example.org:8001", False),
])
def test_a_key_never_crosses_the_network_unencrypted(url, sent):
    assert (keys([node()], [backend(1, url)]).get(url) == KEY) is sent


@pytest.mark.parametrize("other", [NEW, None])
def test_no_key_goes_to_an_address_of_two_nodes(other):
    """https://proxy/one and https://proxy/two: a key belongs to one of them."""
    for first, second in ((KEY, other), (other, KEY)):
        table = keys([node(1, first), node(2, second)], [backend(1, "https://proxy/one"), backend(2, "https://proxy/two", 2)])
        assert table.get("https://proxy/one/v1") is table.get("https://proxy/two/v1") is None
    # Two ports of one host name are two addresses, but nothing is known of a third one.
    table = keys([node(1), node(2, other)], [backend(1, "https://proxy:1"), backend(2, "https://proxy:2", 2)])
    assert (table.get("https://proxy:1"), table.get("https://proxy:2"), table.get("https://proxy:3")) == (KEY, other, None)


def test_a_server_without_a_node_gets_no_key_of_its_neighbour():
    """One host name can stand for several machines behind it."""
    nodes, theirs = [node(sidecar_url="https://gw:8007")], backend(2, "https://gw:8002", None)
    table = keys(nodes, iter([backend(1, "https://gw:8001"), theirs]))
    assert [table.get(f"https://gw:{port}") for port in (8001, 8002, 8007, 8009)] == [KEY, None, KEY, KEY]
    theirs.url = "https://gw:8001/other"  # the node's own address
    assert keys(nodes, [backend(1, "https://gw:8001"), theirs]).get("https://gw:8001") == KEY


@pytest.mark.parametrize("bad", [KEY + "\n", "short", "k" * 39 + " ", "k" * 47, ""])
def test_a_key_no_header_can_hold_is_not_sent(bad, monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(server_keys, "logger", log)
    assert keys([node(key=bad)], [backend(1, "https://gpu-1:8001")]).get("https://gpu-1:8001") is None
    assert log.warning.called is bool(bad)
    assert not bad or bad not in str(log.warning.call_args)


def test_the_sidecar_gets_its_own_key_or_the_servers():
    ask = server_keys.sidecar_key
    assert ask(node(sidecar_url="https://gpu-1:8007")) == KEY
    assert ask(node(sidecar_url="https://gpu-1:8007", sidecar_key=SIDECAR)) == SIDECAR
    assert ask(node(sidecar_url="http://gpu-1:8007", sidecar_key=SIDECAR)) == SIDECAR
    assert ask(node(sidecar_url="http://gpu-1:8007")) is None
    assert ask(node(key=None, sidecar_url="https://gpu-1:8007")) is None
    assert ask(node(key=KEY + "\n", sidecar_url="https://gpu-1:8007")) is None  # the log would quote it


# -- sending it ------------------------------------------------------------------


async def test_a_living_client_follows_a_change_and_a_redirect_carries_no_key(table):
    seen = []

    def server(request):
        seen.append((request.url.host, request.headers.get(HEADER)))
        return httpx.Response(307, headers={"Location": "https://elsewhere/"}) if request.url.path == "/away" else httpx.Response(200)

    nodes, backends = [node()], [backend(1, "https://gpu-1:8001")]
    table.replace(nodes, backends)
    async with server_keys.client(transport=httpx.MockTransport(server), follow_redirects=True) as client:
        await client.get("https://gpu-1:8001/v1/models")
        await client.get("https://gpu-1:8001/away")
        nodes[0].server_key = NEW
        table.replace(nodes, backends)
        await client.post("https://gpu-1:8001/v1/chat/completions", json={}, headers={HEADER: "from a caller"})
        await client.get("https://elsewhere/", headers={HEADER: "from a caller"})
    assert seen == [("gpu-1", KEY), ("gpu-1", KEY), ("elsewhere", None), ("gpu-1", NEW), ("elsewhere", None)]


# Files that talk to something that is not one of our model servers, and how many
# clients each opens. For a new one: does it call our servers? Then it needs
# server_keys.client(...). Otherwise raise the number.
OUTSIDE = {
    "core/server_keys.py": 1, "core/server_answers.py": 1,  # the clients themselves
    "dashboard/azure_auth.py": 1, "dashboard/sso/oidc.py": 2, "security/entra_tokens.py": 1,  # sign-in
    "services/search/brave.py": 2, "services/search/searxng.py": 2, "services/web_search.py": 1,  # web search
    "services/model_enrichment.py": 1,  # this gateway itself
}
OPENS = {"AsyncClient", "Client", "get", "post", "put", "patch", "delete", "request", "stream", "head", "AsyncHTTPTransport"}


def _opened(source: str) -> int:
    tree = ast.parse(source)
    types = {id(x) for n in ast.walk(tree) for note in (getattr(n, "annotation", None), getattr(n, "returns", None))
             if note is not None for x in ast.walk(note)}
    names = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name == "httpx"}
    found = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in OPENS and id(n) not in types
             and isinstance(n.value, ast.Name) and n.value.id in names]
    found += [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "httpx" and {a.name for a in n.names} & OPENS]
    found += [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
              and {(getattr(n, "module", None) or a.name).split(".")[0] for a in n.names} & {"aiohttp", "requests", "urllib3"}]
    return len(found)


def test_every_client_for_our_servers_sends_the_key():
    opened = {p.relative_to(APP).as_posix(): _opened(p.read_text()) for p in APP.rglob("*.py")
              if not p.relative_to(APP).as_posix().startswith(("tests/", "db/migrations/"))}
    assert {name: n for name, n in opened.items() if n} == OUTSIDE
    for way_round in ("import httpx as h\nmake = h.AsyncClient", "from httpx import AsyncClient", "def f():\n import httpx\n httpx.get('u')", "import requests"):
        assert _opened(way_round), way_round
    assert _opened("import httpx\ndef f(c: httpx.AsyncClient) -> httpx.AsyncClient: raise httpx.HTTPError('x')") == 0


# -- the registry ------------------------------------------------------------------


@pytest.fixture
def database(monkeypatch):
    """One node with two servers, for the registry and the check."""
    db = NS(nodes=[node(sidecar_url="https://gpu-1:8007")], version=3, bumped=0,
            backends=[backend(1, "https://gpu-1:8001"), backend(2, "https://gpu-1:11434", engine=BackendEngine.OLLAMA)])

    @asynccontextmanager
    async def context():
        yield MagicMock(commit=AsyncMock(), flush=AsyncMock())

    async def update_node(_db, node_id, _clear_fields=(), **fields):
        for name, value in {**fields, **dict.fromkeys(_clear_fields)}.items():
            setattr(db.nodes[0], name, value)
        return db.nodes[0]

    async def bump(_db):
        db.bumped += 1

    for name, value in {
        "get_all_nodes": AsyncMock(side_effect=lambda db_=None, **k: list(db.nodes)),
        "get_all_backends": AsyncMock(side_effect=lambda db_=None, **k: list(db.backends)),
        "get_node_by_id": AsyncMock(side_effect=lambda _db, i: next((n for n in db.nodes if n.id == i), None)),
        "get_backend_by_id": AsyncMock(side_effect=lambda _db, i: next((b for b in db.backends if b.id == i), None)),
        "update_node": update_node, "bump_registry_version": bump, "log_admin_action": AsyncMock(),
    }.items():
        monkeypatch.setattr(crud, name, value)
    for module in (registry_mod, routes, admin_api):
        monkeypatch.setattr(module, "get_async_db_context", context)
    return db


async def test_a_new_key_is_used_at_once_and_by_the_sidecar(database, table, monkeypatch):
    registry = registry_mod.BackendRegistry()
    monkeypatch.setattr(registry, "_collect_node_telemetry", AsyncMock())
    await registry._load_backends_from_db()
    assert table.get("https://gpu-1:8001/health") == KEY
    assert registry._sidecar_clients[1].sidecar_key == KEY

    seen = []
    bump = crud.bump_registry_version
    async def bumped(db):
        await bump(db)
        seen.append(registry._registry_version)
    monkeypatch.setattr(crud, "bump_registry_version", bumped)
    await registry.update_node(1, server_key=NEW)
    assert table.get("https://gpu-1:8001/health") == NEW
    assert registry._sidecar_clients[1].sidecar_key == NEW
    assert seen == [registry._registry_version - 1]  # the other processes were told

    await registry.update_node(1, sidecar_key=SIDECAR)
    assert registry._sidecar_clients[1].sidecar_key == SIDECAR
    await registry.update_node(1, _clear_fields=["server_key", "sidecar_key"])
    assert table.get("https://gpu-1:8001/health") is None
    assert registry._sidecar_clients[1].sidecar_key is None


async def test_a_change_while_a_process_starts_is_loaded_afterwards(database, monkeypatch):
    registry, order = registry_mod.BackendRegistry(), []
    async def version(_db):
        order.append("version")
        return 3
    async def load():
        order.append("load")
        raise RuntimeError("far enough")
    monkeypatch.setattr(crud, "get_registry_version", version)
    monkeypatch.setattr(registry, "_load_backends_from_db", load)
    with pytest.raises(RuntimeError):
        await registry.start()
    assert order == ["version", "load"]


@pytest.mark.parametrize("make", [VLLMAdapter, OllamaAdapter])
@pytest.mark.parametrize("status", [401, 403])
async def test_a_server_that_refuses_mindrouter_is_not_healthy(make, status, database, monkeypatch):
    """Before, it was marked healthy, without models, and stayed so."""
    monkeypatch.setattr(server_keys, "httpx", _Httpx(httpx.MockTransport(lambda r: httpx.Response(status))))
    adapter = make("https://gpu-1:8001")
    with pytest.raises(ServerRefused):
        await adapter.discover_capabilities()
    registry = registry_mod.BackendRegistry()
    registry._adapters = {1: adapter}
    database.backends[0].status = BackendStatus.UNHEALTHY
    await registry._discover_backend(1)
    assert database.backends[0].status == BackendStatus.UNHEALTHY
    assert 1 not in registry._capabilities  # so it is asked again once it answers
    assert not (await adapter.health_check()).is_healthy
    await adapter.close()


async def test_a_list_that_needs_another_key_does_not_make_a_server_refused(monkeypatch):
    """Such as a video worker with a key of its own: healthy, and asked once."""
    def server(request):
        return httpx.Response(401 if request.url.path == "/v1/models" else 200, json={"version": "1.2"})

    monkeypatch.setattr(server_keys, "httpx", _Httpx(httpx.MockTransport(server)))
    registry = registry_mod.BackendRegistry()
    for engine, own_key in ((BackendEngine.VIDEO, True), (BackendEngine.STT, True), (BackendEngine.TTS, True), (BackendEngine.VLLM, False)):
        adapter = registry._create_adapter(backend(1, "https://gpu-1:8001", engine=engine))
        if own_key:
            found = await adapter.discover_capabilities()
            assert found.is_healthy and found.models == [] and found.engine_version == "1.2"
        else:  # not remembered as a server without models: it is asked again
            with pytest.raises(ServerRefused):
                await adapter.discover_capabilities()
        await adapter.close()


async def test_a_key_is_really_stored_used_and_removed(monkeypatch, table):
    """The real database functions, through the registry and its own sessions."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with engine.begin() as conn:
        await conn.run_sync(lambda c: Base.metadata.create_all(
            c, tables=[Base.metadata.tables[t] for t in ("nodes", "backends", "models", "registry_meta")]))

    @asynccontextmanager
    async def context():
        async with sessions() as db:
            yield db
            await db.commit()

    monkeypatch.setattr(registry_mod, "get_async_db_context", context)
    registry = registry_mod.BackendRegistry()
    for name in ("_collect_node_telemetry", "_discover_backend"):
        monkeypatch.setattr(registry, name, AsyncMock())

    async def state():
        async with context() as db:
            stored = (await crud.get_node_by_name(db, "gpu-1")).server_key
        return stored, table.get("https://other-name:8001"), registry._sidecar_clients[saved.id].sidecar_key

    saved = await registry.register_node(name="gpu-1", sidecar_url="https://gpu-1:8007", server_key=KEY)
    await registry.register_backend(name="m", url="https://other-name:8001", engine=BackendEngine.VLLM, node_id=saved.id)
    assert await state() == (KEY,) * 3
    for changes, key in (({"server_key": NEW}, NEW), ({"hostname": "x"}, NEW), ({"_clear_fields": ["server_key"]}, None)):
        await registry.update_node(saved.id, **changes)
        assert await state() == (key,) * 3
    await engine.dispose()


async def test_of_two_changes_at_once_the_table_has_both(database, table, monkeypatch):
    registry = registry_mod.BackendRegistry()
    first = asyncio.Event()
    real, calls = crud.get_all_backends, []

    async def slow(*a, **k):
        calls.append(1)
        if len(calls) == 1:  # the first change has read the nodes, and is held up here
            first.set()
            await asyncio.sleep(0.05)
        return await real(*a, **k)

    monkeypatch.setattr(crud, "get_all_backends", slow)
    database.nodes = [node(sidecar_url="https://gpu-1:8007")]
    one = asyncio.create_task(registry._bump_registry_version())
    await first.wait()
    database.nodes = [node(key=NEW, sidecar_url="https://gpu-1:8007")]
    await registry._bump_registry_version()
    await one
    assert table.get("https://gpu-1:8001") == NEW


def test_the_api_registers_in_the_registrys_own_session():
    """Otherwise the new server is not committed yet when the keys are read."""
    assert "db" not in inspect.signature(registry_mod.BackendRegistry.register_backend).parameters


def test_the_migration_adds_the_column_of_the_model():
    source = next((APP / "db" / "migrations" / "versions").glob("*_100_server_key.py")).read_text()
    column = Node.__table__.c.server_key
    assert f"server_key VARCHAR({column.type.length})" in source and column.nullable
    assert server_keys.KEY_FORM.fullmatch("k" * 46) and column.type.length >= 46


# -- requests of users ----------------------------------------------------------------


def _run(svc, streaming):
    async def go():
        if streaming:
            return [chunk async for chunk, _ in svc._proxy_stream_with_retry(REQUEST, JOB, user=None)]
        return [(await svc._proxy_with_retry(REQUEST, JOB, user=None))[0]]
    return asyncio.run(go())


def _gated(monkeypatch, answers, status=401):
    """A service whose servers ``answers`` maps to True (works), False (refuses) or an error."""
    svc = _service(monkeypatch, [], backends=tuple(answers))

    def answer(backend):
        svc.attempts.append(backend.id)
        if answers[backend.id] is False:
            raise _status_error(status, "<html>401 from https://gpu-1:8001</html>")
        if answers[backend.id] is not True:
            raise answers[backend.id]
        return {"ok": True}

    async def whole(request, backend):
        return answer(backend)

    async def stream(request, backend):
        yield answer(backend)

    svc._proxy_chat_request, svc._proxy_stream_request = whole, stream
    return svc


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("status", [401, 403])
def test_another_server_takes_over_when_one_refuses(monkeypatch, streaming, status):
    svc = _gated(monkeypatch, {1: False, 2: True}, status)
    assert _run(svc, streaming) == [{"ok": True}]
    assert svc.attempts == [1, 2]
    assert svc._scheduler.released == 1
    assert svc._registry.failures == []  # one refusal says nothing about the server's health


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("servers", [{1: False}, {1: False, 2: False}])
def test_a_refusal_is_not_shown_as_the_users_own(monkeypatch, streaming, servers):
    svc = _gated(monkeypatch, servers)
    with pytest.raises(HTTPException) as error:
        _run(svc, streaming)
    assert error.value.status_code == 503
    assert "not a problem with your API key" in error.value.detail
    assert "gpu-1" not in str(error.value.detail)
    assert svc.attempts == list(servers)  # nobody is asked twice
    assert svc._scheduler.released == len(servers)
    assert svc._registry.failures == []


@pytest.mark.parametrize("streaming", [False, True])
def test_other_refusals_still_reach_the_user(monkeypatch, streaming):
    svc = _gated(monkeypatch, {1: _status_error(400, "too long"), 2: True})
    with pytest.raises(HTTPException) as error:
        _run(svc, streaming)
    assert (error.value.status_code, svc.attempts) == (400, [1])


@pytest.mark.parametrize("streaming", [False, True])
def test_a_refusing_server_is_not_asked_again_but_a_stumbling_one_is(monkeypatch, streaming):
    answers = {1: False, 2: _status_error(500, "a one-time fault")}
    svc = _gated(monkeypatch, answers)
    svc._registry.report_live_failure = AsyncMock(side_effect=lambda i: answers.update({i: True}))
    assert _run(svc, streaming) == [{"ok": True}]
    assert svc.attempts == [1, 2, 2]


@pytest.mark.parametrize("code", [401, 403])
@pytest.mark.parametrize("servers", [1, 2])
def test_a_refusal_inside_a_stream_is_not_the_users_either(monkeypatch, code, servers):
    """Before the first text it is a refusal like any other: every server is asked
    once, and nobody's requests can take a server offline."""
    svc = _service(monkeypatch, [], backends=tuple(range(1, servers + 1)))
    late = False

    async def stream(request, backend):
        svc.attempts.append(backend.id)
        backend.url = "https://gpu-1:8001"
        if late:
            yield {"text": "Hel"}
        raise_for_stream_error({"error": {"message": "policy 12", "code": code}})
        yield

    svc._proxy_stream_request = stream
    with pytest.raises(HTTPException) as error:
        _run(svc, True)
    assert (error.value.status_code, error.value.detail) == (503, server_keys.REFUSED_DETAIL)
    assert svc.attempts == list(range(1, servers + 1)) and svc._registry.failures == []
    late = True
    with pytest.raises(HTTPException) as error:
        _run(svc, True)
    assert error.value.status_code == 502


@pytest.mark.parametrize("streaming", [False, True])
def test_the_administrator_finds_the_servers_reason_in_the_log(monkeypatch, streaming):
    logged = MagicMock()
    monkeypatch.setattr(inference, "logger", logged)
    with pytest.raises(HTTPException) as error:
        _run(_gated(monkeypatch, {1: False}), streaming)
    assert "401 from" not in str(error.value.detail)
    entry = next(c for c in logged.error.call_args_list if c.args == ("backend_refused_mindrouter",))
    assert "401 from https://gpu-1:8001" in entry.kwargs["detail"]


@pytest.mark.parametrize("status", [401, 403])
async def test_a_video_or_3d_job_is_tried_again_and_shows_no_page_of_the_server(monkeypatch, status):
    monkeypatch.setattr(server_keys, "httpx", _Httpx(httpx.MockTransport(lambda r: httpx.Response(status, text="<html>gpu-1</html>"))))
    for worker in (video_worker_client.HttpVideoWorkerClient(), mesh_worker_client.HttpMeshWorkerClient()):
        with pytest.raises(video_worker_client.WorkerSubmitError, match="refused MindRouter") as error:
            await worker.submit("https://gpu-1:8006", {})
        assert error.value.retryable and "gpu-1" not in str(error.value)


async def test_a_letter_scored_decision_asks_another_server(monkeypatch):
    asked = []

    def server(request):
        asked.append(request.url.host)
        return httpx.Response(401)

    async def pick(model, exclude=(), **_):
        return next((b for b in (backend(1, "https://gpu-1:1"), backend(2, "https://gpu-2:1")) if b.id not in (exclude or ())), None)

    monkeypatch.setattr(server_keys, "httpx", _Httpx(httpx.MockTransport(server)))
    monkeypatch.setattr(vllm_logprobs, "get_registry", lambda: MagicMock(pick_available_backend=pick, report_live_failure=AsyncMock()))
    question = BooleanQuestion(id="q", type="boolean", question="is it?")
    with pytest.raises(DecisionBackendError) as error:
        await vllm_logprobs.VLLMLogprobsBackend().decide(DecisionRequest(state="s", questions=[question]), "m")
    assert error.value.status_code == 502
    assert set(asked) == {"gpu-1", "gpu-2"}


async def test_deleting_a_model_does_not_answer_401(database, monkeypatch):
    monkeypatch.setattr(server_keys, "httpx", _Httpx(httpx.MockTransport(lambda r: httpx.Response(401))))
    with pytest.raises(HTTPException) as error:
        await admin_api.ollama_delete(2, None, admin_api.OllamaDeleteRequest(model="m"), admin=NS(id=1), db=None)
    assert error.value.status_code == 502


# -- asking a server about a key ----------------------------------------------------------


class _Httpx:
    """httpx, but every client uses this transport."""

    def __init__(self, transport):
        self._transport = transport

    def __getattr__(self, name):
        return getattr(httpx, name)

    def AsyncClient(self, **kwargs):
        return httpx.AsyncClient(**{**kwargs, "transport": self._transport})


@pytest.fixture
def servers(monkeypatch):
    """Port -> the keys that server accepts; None: any request, "off": no answer."""
    servers = NS(accept={8001: {KEY}, 11434: {KEY}, 8007: {KEY}}, asked=[])

    def answer(request):
        port, key = request.url.port, request.headers.get(HEADER)
        servers.asked.append((port, request.url.path, key))
        accepts = servers.accept[port]
        if accepts == "off":
            raise httpx.ConnectError("no route")
        if port == 8007:
            key = request.headers.get("X-Sidecar-Key")
        return httpx.Response(200 if accepts is None or key in accepts else 401, json={})

    for module in (server_keys, server_answers):
        monkeypatch.setattr(module, "httpx", _Httpx(httpx.MockTransport(answer)))
    return servers


async def test_check_says_how_every_address_reacts(database, servers):
    async def results():
        return [(a["name"], a["result"], a["key_sent"]) for a in await server_key_check.check(None, database.nodes[0])]

    assert await results() == [("model-1", "protected", True), ("model-2", "protected", True), ("sidecar", "protected", True)]
    assert {(port, path) for port, path, _ in servers.asked} == {(8001, "/v1/models"), (11434, "/api/tags"), (8007, "/gpu-info")}
    servers.accept = {8001: None, 11434: {NEW}, 8007: "off"}
    assert await results() == [("model-1", "open", True), ("model-2", "refused", True), ("sidecar", "unreachable", True)]
    database.backends = [backend(1, "http://gpu-1:8001")]
    database.nodes[0].sidecar_url = None
    assert await results() == [("model-1", "open", False)]
    assert servers.asked[-1][2] is None


@pytest.mark.parametrize("engine,path", [
    ("VLLM", "/v1/models"), ("DIFFUSION", "/v1/models"), ("MESH", "/v1/models"),
    # Their list of models can need a key of their own:
    ("VIDEO", "/health"), ("TTS", "/health"), ("STT", "/health"),
    ("DECISION", "/health"), ("EXTRACT", "/health"), ("MATTING", "/health"), ("DLP", "/healthz"),
])
def test_what_the_check_asks(engine, path):
    asked = backend(1, "https://gpu-1:8001", engine=BackendEngine[engine])
    assert server_key_check._addresses(node(), [node()], [asked])[0].path == path


async def test_the_new_key_is_tested_and_not_the_saved_one(database, servers, table):
    """A client that sends the saved key by itself would let every typing error through."""
    table.replace(database.nodes, database.backends)
    with pytest.raises(server_key_check.KeyNotSaved, match=r"model-1, model-2") as error:
        await server_key_check.check_change(None, database.nodes[0], {"server_key": NEW})
    assert NEW not in str(error.value) and KEY not in str(error.value)
    assert {key for _, _, key in servers.asked} == {KEY, NEW}


@pytest.mark.parametrize("accept,change,saved", [
    ({8001: {KEY, NEW}, 11434: {KEY, NEW}, 8007: {KEY}}, {"server_key": NEW}, True),   # the sidecar follows later
    ({8001: {KEY, NEW}, 11434: {KEY}, 8007: {KEY}}, {"server_key": NEW}, False),       # one port was forgotten
    ({8001: {NEW}, 11434: {NEW}, 8007: {KEY}}, {"server_key": NEW}, True),             # corrects a wrong key
    ({8001: "off", 11434: "off", 8007: "off"}, {"server_key": NEW}, True),
    ({8001: None, 11434: None, 8007: None}, {"server_key": NEW}, True),
    ({8001: {KEY}, 11434: None, 8007: None}, {"_clear_fields": ["server_key"]}, False),
    ({8001: None, 11434: None, 8007: {KEY}}, {"_clear_fields": ["server_key"]}, False),  # the sidecar still needs it
    ({8001: None, 11434: None, 8007: {KEY}}, {"_clear_fields": ["server_key"], "sidecar_key": KEY}, True),
    ({8001: None, 11434: None, 8007: "off"}, {"_clear_fields": ["server_key"]}, True),
    ({8001: {KEY}, 11434: {KEY}, 8007: {SIDECAR}}, {"_clear_fields": ["sidecar_key"]}, False),
    ({8001: {KEY}, 11434: {KEY}, 8007: {KEY}}, {"_clear_fields": ["sidecar_key"]}, True),
])
async def test_a_change_that_would_lock_mindrouter_out_is_not_saved(database, servers, accept, change, saved):
    servers.accept = accept
    if "sidecar_key" in change.get("_clear_fields", ()):
        database.nodes[0].sidecar_key = SIDECAR
    try:
        await server_key_check.check_change(None, database.nodes[0], change)
        assert saved
    except server_key_check.KeyNotSaved as error:
        assert not saved and error.status_code == 409


async def test_a_sidecar_over_http_keeps_its_own_key(database, servers):
    """It would get no key at all, also when it was given the server key already."""
    database.nodes[0].sidecar_url, database.nodes[0].sidecar_key = "http://gpu-1:8007", SIDECAR
    for knows in (SIDECAR, KEY):
        servers.accept[8007] = {knows}
        with pytest.raises(server_key_check.KeyNotSaved, match="https"):
            await server_key_check.check_change(None, database.nodes[0], {"_clear_fields": ["sidecar_key"]})


HTTP, HTTPS = "http://gpu-1:8007", "https://gpu-1:8007"


@pytest.mark.parametrize("url,own_key,knows,change,message", [
    # A sidecar that never used the server key does not keep it here.
    (HTTP, None, SIDECAR, {"_clear_fields": ["server_key"]}, None),
    (HTTPS, None, SIDECAR, {"_clear_fields": ["server_key"]}, None),
    # Its own key works, and goes in the same request in which the server gets one.
    (HTTP, SIDECAR, SIDECAR, {"server_key": NEW, "_clear_fields": ["sidecar_key"]}, "https"),
    (HTTP, None, SIDECAR, {"server_key": NEW, "_clear_fields": ["sidecar_key"]}, None),  # there was none
    (HTTPS, None, KEY, {"server_key": NEW, "_clear_fields": ["sidecar_key"]}, None),
    (HTTPS, SIDECAR, SIDECAR, {"server_key": NEW, "_clear_fields": ["sidecar_key"]}, "does not accept"),
    # The address changes in the same request.
    (HTTPS, None, KEY, {"_clear_fields": ["server_key", "sidecar_url"]}, None),
    (HTTP, SIDECAR, KEY, {"sidecar_url": HTTPS, "_clear_fields": ["sidecar_key"]}, None),
    (HTTPS, SIDECAR, KEY, {"sidecar_url": HTTP, "_clear_fields": ["sidecar_key"]}, "https"),
    # What to do depends on who refuses: the sidecar, or the gate in front of it.
    (HTTPS, None, KEY, {"_clear_fields": ["server_key"]}, "under Edit"),
    (HTTPS, SIDECAR, KEY, {"_clear_fields": ["server_key"]}, "Open the sidecar's port"),
    (HTTPS, None, KEY, {"_clear_fields": ["server_key"], "sidecar_key": "mistyped"}, "you entered"),
])
async def test_the_sidecar_in_a_change(database, servers, monkeypatch, url, own_key, knows, change, message):
    database.nodes[0].sidecar_url, database.nodes[0].sidecar_key = url, own_key
    servers.accept = {8001: None, 11434: None, 8007: {knows}}
    if message and "port" in message:  # it wants the server key in the gate's own header
        monkeypatch.setattr(server_key_check, "_accepts", AsyncMock(
            side_effect=lambda address, headers: not address.is_sidecar or headers.get(server_keys.HEADER) == KEY))
    try:
        await server_key_check.check_change(None, database.nodes[0], change)
        assert message is None
    except server_key_check.KeyNotSaved as error:
        assert message and message in str(error)


async def test_removing_a_key_that_is_not_there_changes_nothing(database, servers):
    database.nodes[0].server_key = None
    servers.accept[8007] = {SIDECAR}
    await server_key_check.check_change(None, database.nodes[0], {"name": "x", "_clear_fields": ["server_key"]})


async def test_only_changes_of_the_server_key_ask_the_server(database, servers):
    for change in ({"name": "x"}, {"sidecar_key": "new"}, {"_clear_fields": ["hostname"]}):
        await server_key_check.check_change(None, database.nodes[0], change)
    database.nodes[0].server_key = None  # no server key to fall back to: as before
    await server_key_check.check_change(None, database.nodes[0], {"_clear_fields": ["sidecar_key"]})
    assert servers.asked == []


@pytest.mark.parametrize("bad", ["", "short", KEY + "\n", "k" * 31, "k" * 47, "k" * 39 + '"', "k" * 39 + "é"])
async def test_a_key_must_have_the_right_form(database, servers, bad):
    with pytest.raises(server_key_check.KeyNotSaved) as error:
        await server_key_check.check_change(None, database.nodes[0], {"server_key": bad})
    assert error.value.status_code == 400 and (not bad or bad not in str(error.value))
    assert servers.asked == []


async def test_two_servers_cannot_have_the_same_key(database, servers):
    database.nodes.append(node(2, NEW))
    for changed in (database.nodes[0], None):
        with pytest.raises(server_key_check.KeyNotSaved, match="gpu-2 has this key already"):
            await server_key_check.check_change(None, changed, {"server_key": NEW})
    servers.accept = {8001: None, 11434: None, 8007: None}
    await server_key_check.check_change(None, database.nodes[0], {"server_key": KEY})  # its own again


# -- the API and the page -----------------------------------------------------------------


@pytest.fixture
def admin(database, servers, monkeypatch):
    saved = []

    async def update_node(node_id, **changes):
        saved.append(changes)
        return await crud.update_node(None, node_id, **changes)

    who = NS(id=7, group=NS(is_admin=True))
    for module in (routes, admin_api):
        monkeypatch.setattr(module, "get_registry", lambda: NS(update_node=update_node))
    monkeypatch.setattr(routes, "get_session_user_id", lambda request: who.id)
    monkeypatch.setattr(crud, "get_user_by_id", AsyncMock(side_effect=lambda db, i: who))
    monkeypatch.setattr(routes, "get_client_ip", lambda request: "10.0.0.9")
    monkeypatch.setattr(admin_api, "_get_client_ip", lambda request: "10.0.0.9")

    async def post(body):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()

        async def receive():
            return {"type": "http.request", "body": raw, "more_body": False}

        answer = await routes.change_node_keys(Request({"type": "http", "headers": [], "method": "POST"}, receive), 1, db=None)
        assert KEY not in answer.body.decode() and NEW not in answer.body.decode()
        return answer.status_code, json.loads(answer.body)

    return NS(post=post, saved=saved, who=who)


async def test_the_page_saves_and_removes_keys(admin, servers):
    status, answer = await admin.post({"server_key": NEW})
    assert (status, answer["ok"]) == (409, False) and "Change the server first" in answer["error"]
    assert admin.saved == [] and not crud.log_admin_action.called

    servers.accept = {8001: {KEY, NEW}, 11434: {KEY, NEW}, 8007: {KEY}}
    assert await admin.post({"server_key": f" {NEW}\n"}) == (200, {"ok": True})
    servers.accept = dict.fromkeys(servers.accept)
    assert await admin.post({"server_key": None}) == (200, {"ok": True})
    assert await admin.post({"sidecar_key": None}) == (200, {"ok": True})
    assert admin.saved == [{"server_key": NEW}, {"_clear_fields": ["server_key"]}, {"_clear_fields": ["sidecar_key"]}]
    logged = [call.kwargs for call in crud.log_admin_action.await_args_list]
    assert [(entry["action"], entry["entity_id"], entry["user_id"]) for entry in logged] == [("node.keys", "1", 7)] * 3
    assert NEW not in str([crud._hide_secrets(entry["after_value"]) for entry in logged])


@pytest.mark.parametrize("body", [b"", b"no json", b"[]", {}, {"sidecar_key": "x"}, {"server_key": KEY, "name": "x"}, {"server_key": 5}, {"server_key": int("7" * 40)}])
async def test_the_page_takes_nothing_else(admin, body):
    status, answer = await admin.post(body)
    assert status == 400 and not answer["ok"]
    assert admin.saved == []


async def test_only_administrators_get_there(admin, database):
    for who, status in ((NS(id=None), 401), (NS(id=7, group=None), 403), (NS(id=7, group=NS(is_admin=False)), 403)):
        admin.who.__dict__.clear()
        admin.who.__dict__.update(who.__dict__)
        assert (await admin.post({"server_key": None}))[0] == status
        assert (await routes.check_node_key(None, 1, db=None)).status_code == status
    admin.who.__dict__.update(id=7, group=NS(is_admin=True))
    assert (await routes.check_node_key(None, 99, db=None)).status_code == 404
    assert admin.saved == []


async def test_the_api_does_the_same(admin, servers, database):
    async def patch(**fields):
        return await admin_api.update_node(1, None, admin_api.NodeUpdateRequest(**fields), admin=NS(id=7), db=None)

    with pytest.raises(HTTPException) as error:
        await patch(server_key=NEW)
    assert error.value.status_code == 409 and admin.saved == []
    servers.accept = dict.fromkeys(servers.accept)
    answer = await patch(server_key=NEW + "\n")
    assert admin.saved == [{"server_key": NEW}]
    assert answer.server_key_set and NEW not in answer.model_dump_json()
    logged = crud.log_admin_action.await_args.kwargs["after_value"]
    assert crud._hide_secrets(logged) == {"server_key": "[hidden]"}
    assert not (await patch(server_key=None)).server_key_set

    found = await admin_api.check_node_key(1, admin=NS(id=7), db=None)
    assert not found["server_key_set"] and [a["result"] for a in found["addresses"]] == ["open"] * 3
    with pytest.raises(HTTPException) as error:
        await admin_api.check_node_key(99, admin=NS(id=7), db=None)
    assert error.value.status_code == 404


async def test_a_new_node_needs_a_key_of_its_own(admin, database, monkeypatch):
    monkeypatch.setattr(crud, "get_node_by_name", AsyncMock(return_value=None))
    register = AsyncMock(return_value=node(2, NEW))
    monkeypatch.setattr(admin_api, "get_registry", lambda: NS(register_node=register))
    for key, status in (("short", 400), (KEY, 409)):
        with pytest.raises(HTTPException) as error:
            await admin_api.register_node(None, admin_api.NodeRegisterRequest(name="gpu-2", server_key=key), admin=NS(id=7), db=None)
        assert error.value.status_code == status and not register.called
    answer = await admin_api.register_node(None, admin_api.NodeRegisterRequest(name="gpu-2", server_key=NEW), admin=NS(id=7), db=None)
    assert register.await_args.kwargs["server_key"] == NEW and answer.server_key_set


async def test_restored_keys_are_used_without_a_restart(admin, database, monkeypatch):
    file = NS(read=AsyncMock(return_value=b'{"metadata": {}}'))
    monkeypatch.setattr(crud, "import_config_tables", AsyncMock(return_value={}))
    monkeypatch.setattr(routes.templates, "TemplateResponse", lambda request, name, context: context)
    db = MagicMock(commit=AsyncMock())
    shown = await routes.admin_backup_restore(NS(form=AsyncMock(return_value={"backup_file": file})), db=db)
    assert shown["error"] is None and database.bumped == 1 and db.commit.called


def test_the_key_stays_out_of_exports():
    row = {"id": 1, "server_key": KEY, "sidecar_key": SIDECAR}
    shown = crud._redact_row("nodes", row)
    assert KEY not in str(shown) and SIDECAR not in str(shown)


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("key", [KEY, None])
@pytest.mark.parametrize("sidecar_key", [SIDECAR, None])
@pytest.mark.parametrize("url,private", [("https://gpu-1:8007", True), ("http://gpu-1:8007", False), ("http://localhost:8007", True)])
def test_the_page_never_contains_a_key(read_only, key, sidecar_key, url, private):
    shown = node(key=key, sidecar_url=url, sidecar_key=sidecar_key)
    template = routes.templates.env.get_template("admin/nodes.html")
    html = "".join(template.blocks["content"](template.new_context({
        "nodes": [{"node": shown, "backends": [], "gpu_devices": []}], "is_read_only": read_only, "success": None, "error": None,
    })))
    assert KEY not in html and SIDECAR not in html
    assert ("Not set" in html) is (key is None)
    assert ("btn-key-new" in html) is ("btn-key-check" in html) is ("key-editor" in html) is not read_only
    assert ('data-field="server_key"' in html) is (bool(key) and not read_only)
    assert ('data-field="sidecar_key"' in html) is (bool(key and sidecar_key) and private and not read_only)
    assert (">Server key</span>" in html) is (bool(key) and not sidecar_key and private)
