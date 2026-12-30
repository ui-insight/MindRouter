"""A broken or hostile model server cannot hurt the gateway (2.9.144).

The gateway asks every server for its health, models, versions and metrics. A
real local HTTP server sends what a broken or taken-over one could send, and
the adapters of all kinds of servers have to cope. test_sidecar_client.py does
the same for the sidecar.
"""

import asyncio
import json
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.core import server_answers as sa

HUGE = 64 * 1024 * 1024
KINDS = ["vllm", "ollama", "dlp", "decision"]
HEALTHY = {"status": "ok", "warm": True, "models": [], "data": []}


def _adapter(kind, url, timeout=5.0):
    # Imported here: other test files swap telemetry modules in sys.modules.
    from backend.app.core.telemetry.adapters.decision import DecisionAdapter
    from backend.app.core.telemetry.adapters.dlp import DlpAdapter
    from backend.app.core.telemetry.adapters.ollama import OllamaAdapter
    from backend.app.core.telemetry.adapters.vllm import VLLMAdapter

    return {"vllm": VLLMAdapter, "ollama": OllamaAdapter, "dlp": DlpAdapter, "decision": DecisionAdapter}[kind](
        url, timeout=timeout
    )


def _http(body, status="200 OK", *headers):
    body = body if isinstance(body, bytes) else json.dumps(body).encode()
    return "\r\n".join([f"HTTP/1.1 {status}", f"Content-Length: {len(body)}", *headers]).encode() + b"\r\n\r\n" + body


@pytest.fixture
async def server(monkeypatch):
    """A local server. `answers` maps a path to the raw bytes it sends, or to a
    function of the request body that returns them; "*" is for the rest."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    state = NS(answers={}, requests=[], sent=0, pause=None)

    async def handle(reader, writer):
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).decode("latin-1")
                length = next((int(x[15:]) for x in head.split("\r\n") if x.lower().startswith("content-length:")), 0)
                body = await reader.readexactly(length)
                path = head.split(" ")[1]
                state.requests.append((path, head))
                raw = state.answers.get(path, state.answers.get("*", _http(b"", "404 Not Found")))
                raw = await raw(body) if callable(raw) else raw
                step = 1 if state.pause else 65536
                for i in range(0, len(raw), step):
                    writer.write(raw[i : i + step])
                    await writer.drain()
                    state.sent += step
                    if state.pause:
                        await asyncio.sleep(state.pause)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    srv = await asyncio.start_server(handle, "127.0.0.1", 0)
    state.url = f"http://127.0.0.1:{srv.sockets[0].getsockname()[1]}"
    yield state
    srv.close()


async def _ask(kind, server, what="health_check", *args, **kwargs):
    adapter = _adapter(kind, server.url, **kwargs)
    try:
        return await getattr(adapter, what)(*args)
    finally:
        await adapter.close()


# -- every kind of server ------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
class TestEveryKind:
    async def test_a_working_server_is_healthy(self, server, kind):
        server.answers["*"] = _http(HEALTHY)
        health = await _ask(kind, server)
        assert health.is_healthy is True and health.status_code == 200
        assert "accept-encoding: identity" in server.requests[0][1].lower()

    async def test_a_huge_answer_is_not_read_to_its_end(self, server, kind):
        server.answers["*"] = _http(json.dumps(HEALTHY).encode().ljust(HUGE))
        health = await _ask(kind, server)
        assert health.is_healthy is False and "larger than" in health.error_message
        assert server.sent < HUGE / 2  # the limit, and what the sockets hold; vLLM is asked at two addresses
        caps = await _ask(kind, server, "discover_capabilities")
        assert caps.models == []

    async def test_an_answer_that_trickles_in_ends_at_the_timeout(self, server, kind):
        server.answers["*"], server.pause = _http(json.dumps(HEALTHY).encode().ljust(2000)), 0.05
        started = time.monotonic()
        health = await _ask(kind, server, timeout=0.3)
        assert health.is_healthy is False
        assert (health.error_message, health.error_kind) == ("Connection timeout", "timeout")
        snapshot = await _ask(kind, server, "get_telemetry", 1, timeout=0.3)
        assert snapshot.backend_id == 1
        assert time.monotonic() - started < 10  # one whole answer would take 100 s

    async def test_no_cookie_is_kept(self, server, kind):
        server.answers["*"] = _http(HEALTHY, "200 OK", "Set-Cookie: a=1", "Set-Cookie: b=2; Path=/x")
        adapter = _adapter(kind, server.url)
        for _ in range(2):
            assert (await adapter.health_check()).is_healthy
        assert list(adapter._client.cookies.jar) == []
        assert "cookie" not in server.requests[-1][1].lower()
        await adapter.close()

    @pytest.mark.parametrize("body", [b"[" * 200_000, b"[1, 2]", b"\xff\xfe", b"null", b'{"models": 7, "data": "x", "version": [], "model": {}}'])
    async def test_nonsense_gives_no_models_and_no_exception(self, server, kind, body):
        server.answers["*"] = _http(body)
        await _ask(kind, server)
        caps = await _ask(kind, server, "discover_capabilities")
        assert (caps.models, caps.loaded_models, caps.engine_version) == ([], [], None)
        await _ask(kind, server, "get_telemetry", 1)

    async def test_what_an_error_quotes_is_short_and_printable(self, server, kind):
        server.answers["*"] = b"HTTP/1.1 200 OK\r\n\x1b[2J<b>" + b"x" * 5000 + b"\r\n\r\n"
        health = await _ask(kind, server)
        assert health.is_healthy is False
        assert health.error_message.isprintable() and len(health.error_message) <= 200


# -- the models of a server ----------------------------------------------------


def _list(kind, entries):
    """The model list of a vLLM or Ollama server, for the address it has there."""
    if kind == "vllm":
        return {"/v1/models": _http({"data": [{**e, "id": e["name"]} if isinstance(e, dict) else e for e in entries]})}
    return {"/api/tags": _http({"models": entries})}


@pytest.mark.parametrize("kind", ["vllm", "ollama"])
class TestModelLists:
    async def test_only_usable_names_are_taken_and_none_is_changed(self, server, kind):
        good = ["org/model-7b", "模型:7b", "<b>\"it's\"</b>", "x" * 200]
        bad = ["", None, 5, ["a"], {"a": 1}, "x" * 201, "a\nb", "a\x00b", "a\u202eb"]
        server.answers = _list(kind, [{"name": n} for n in good + bad] + ["text", None, {"name": good[0]}])
        caps = await _ask(kind, server, "discover_capabilities")
        assert [m.name for m in caps.models] == good

    async def test_a_server_cannot_list_models_without_end(self, server, kind, monkeypatch):
        monkeypatch.setattr(sa, "MAX_MODELS", 20)
        server.answers = _list(kind, [{"name": f"m{i}"} for i in range(5000)])
        caps = await _ask(kind, server, "discover_capabilities")
        assert [m.name for m in caps.models] == [f"m{i}" for i in range(20)]


class TestVllm:
    @pytest.mark.parametrize("value, expected", [
        (8192, 8192), (8192.0, 8192), ("8192", None), (-1, None), (0, None), (2**31, None), (10**400, None), (True, None), ([8192], None),
    ])
    async def test_context_length_fits_its_column(self, server, value, expected):
        server.answers["/v1/models"] = _http({"data": [{"id": "m", "max_model_len": value}]})
        (model,) = (await _ask("vllm", server, "discover_capabilities")).models
        assert model.context_length == expected

    @pytest.mark.parametrize("value, requests, use", [
        ("3.0", 3, None), ("0.5", 0, 50.0), ("1.0", 1, 100.0), ("NaN", 0, None), ("+Inf", 0, None), ("-4", 0, None), ("1e300", 0, None), ("text", 0, None),
    ])
    async def test_metrics_that_cannot_be_true_are_left_out(self, server, value, requests, use):
        server.answers["/metrics"] = _http("".join(
            f'vllm:{name}{{model_name="m"}} {value}\n'
            for name in ("num_requests_running", "num_requests_waiting", "gpu_cache_usage_perc")).encode())
        snapshot = await _ask("vllm", server, "get_telemetry", 1)
        assert (snapshot.active_requests, snapshot.queued_requests, snapshot.gpu_utilization) == (requests, requests, use)

    async def test_the_version_fits_its_column(self, server):
        server.answers["/version"] = _http({"version": "0.1\n<i>" + "x" * 90})
        caps = await _ask("vllm", server, "discover_capabilities")
        assert caps.engine_version == ("0.1<i>" + "x" * 90)[:50]


class TestOllama:
    def _show(self, server, answer):
        server.answers = _list("ollama", [{"name": "m", "details": {"family": "f", "parameter_size": "7B", "quantization_level": "Q4"}}])
        server.answers["/api/show"] = answer

    async def test_details_are_checked(self, server):
        self._show(server, _http({
            "capabilities": ["tools", 5, None, "vision", "x" * 90], "parameters": f"num_ctx {10**30}",
            "details": {"format": ["gguf"], "parent_model": "p" * 300, "families": "llama"},
            "model_info": {"general.architecture": "a", "a.context_length": 2**40, "a.embedding_length": [1, 2**33, 512], "a.block_count": "9"},
        }))
        (model,) = (await _ask("ollama", server, "discover_capabilities")).models
        assert model.capabilities == ["tools", "vision", "x" * 50]
        assert model.supports_tools and model.supports_multimodal
        assert (model.model_format, model.parent_model, model.family) == (None, "p" * 200, "f")
        assert (model.model_max_context, model.context_length, model.embedding_length, model.layer_count) == (None, 4096, 512, None)

    async def test_one_huge_description_does_not_hide_the_model(self, server):
        self._show(server, _http(b"{}".ljust(sa.MAX_ANSWER_BYTES + 1)))
        (model,) = (await _ask("ollama", server, "discover_capabilities")).models
        assert (model.name, model.parameter_count, model.quantization, model.context_length) == ("m", "7B", "Q4", None)

    async def test_few_details_at_a_time_and_an_end_for_all_of_them(self, server, monkeypatch):
        from backend.app.core.telemetry.adapters import ollama as ollama_mod

        monkeypatch.setattr(ollama_mod, "_SHOW_ALL_SECONDS", 0.6)

        busy = []  # how many were being answered, at each request

        async def show(body):
            nonlocal running
            running += 1
            busy.append(running)
            slow = int(json.loads(body)["name"][1:]) >= 8
            await asyncio.sleep(30 if slow else 0.05)
            running -= 1
            return _http({"details": {"format": "gguf"}})

        running = 0
        server.answers = _list("ollama", [{"name": f"m{i}"} for i in range(40)])
        server.answers["/api/show"] = show
        started = time.monotonic()
        caps = await _ask("ollama", server, "discover_capabilities")
        assert time.monotonic() - started < 5
        assert [m.model_format for m in caps.models] == ["gguf"] * 8 + [None] * 32
        assert max(busy) == ollama_mod._SHOW_CONCURRENCY


# -- pull and delete on Admin → Models -----------------------------------------


@pytest.fixture
def admin(monkeypatch, server):
    from backend.app.api import admin_api

    monkeypatch.setattr(admin_api, "_refresh_node_ollama_backends", AsyncMock())
    monkeypatch.setattr(admin_api.crud, "get_backend_by_id", AsyncMock(
        return_value=NS(engine=admin_api.BackendEngine.OLLAMA, url=server.url, node_id=1)))
    monkeypatch.setattr(admin_api.crud, "log_admin_action", AsyncMock())
    monkeypatch.setattr(admin_api, "get_async_db_context", MagicMock(
        return_value=MagicMock(__aenter__=AsyncMock(return_value=AsyncMock()), __aexit__=AsyncMock(return_value=None))))
    monkeypatch.setattr(admin_api, "_get_client_ip", lambda request: "10.0.0.9")
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda seconds: real_sleep(0))  # the pauses between attempts

    async def pull():
        job = admin_api._pull_jobs["job"] = {"status": "pulling", "progress": {}, "error": None}
        try:
            await admin_api._run_ollama_pull("job", server.url, "m", 1)
        finally:
            del admin_api._pull_jobs["job"]
        return job

    async def delete():
        return await admin_api.ollama_delete(1, None, admin_api.OllamaDeleteRequest(model="m"), admin=NS(id=1), db=None)

    return NS(pull=pull, delete=delete, refresh=admin_api._refresh_node_ollama_backends)


class TestPullAndDelete:
    async def test_a_pull_reports_its_progress(self, server, admin):
        steps = [{"status": "pulling abc", "digest": "sha256:abc", "total": 5_000_000_000, "completed": 7}, {"status": "success"}]
        server.answers["/api/pull"] = _http("\n".join(map(json.dumps, steps)).encode())
        job = await admin.pull()
        assert (job["status"], job["error"]) == ("success", None)
        assert job["progress"] == {"status": "success", "digest": "", "total": 0, "completed": 0}
        admin.refresh.assert_awaited_once_with(1)
        server.answers["/api/pull"] = _http(json.dumps(steps[0]).encode())
        assert (await admin.pull())["progress"] == steps[0]

    @pytest.mark.parametrize("raw, message", [
        (_http(b"no such model\n" + b"x" * HUGE, "500 Internal Server Error"), "Ollama returned 500: no such model"),
        (_http(b"x" * HUGE), "a line larger than 65536 bytes"),
        (_http({"error": "\x1b[1m" + "e" * 5000}), "[1m" + "e" * 497),
        (_http({"error": {"code": 5}}), "{'code': 5}"),
    ], ids=["status", "endless-line", "long-error", "error-object"])
    async def test_what_a_failed_pull_says_is_limited(self, server, admin, raw, message):
        server.answers["/api/pull"] = raw
        job = await admin.pull()
        assert (job["status"], job["error"]) == ("error", f"{message} (after 3 attempts)")
        assert server.sent < HUGE
        admin.refresh.assert_not_awaited()

    async def test_a_progress_value_of_the_wrong_kind_is_left_out(self, server, admin):
        server.answers["/api/pull"] = _http({"status": ["<b>"], "digest": 5, "total": "9", "completed": -1})
        assert (await admin.pull())["progress"] == {"status": "", "digest": "", "total": 0, "completed": 0}

    async def test_delete(self, server, admin):
        server.answers["/api/delete"] = _http(b"")
        assert await admin.delete() == {"status": "success", "model": "m"}
        admin.refresh.assert_awaited_once_with(1)

    @pytest.mark.parametrize("raw, status, detail", [
        (_http(b"in use\r\n" + b"x" * 9000, "409 Conflict"), 409, "Ollama delete failed: in use" + "x" * 494),
        (_http(b"", "404 Not Found"), 404, "Model not found on this backend"),
        (_http(b"x" * HUGE, "500 Internal Server Error"), 502, "larger than"),
        (b"nonsense\r\n\r\n", 502, "Failed to reach Ollama at"),
    ], ids=["refused", "missing", "huge", "not-http"])
    async def test_what_a_failed_delete_says_is_limited(self, server, admin, raw, status, detail):
        from fastapi import HTTPException

        server.answers["/api/delete"] = raw
        with pytest.raises(HTTPException) as error:
            await admin.delete()
        assert error.value.status_code == status and detail in error.value.detail
        assert len(error.value.detail) < 700
        admin.refresh.assert_not_awaited()


# -- the voices of a speech server ---------------------------------------------


@pytest.mark.parametrize("raw, voices", [
    (_http({"voices": [{"id": "af_heart"}, {"name": "bella"}, {}, 5, {"id": ["x"]}]}), ["af_heart", "bella"]),
    (_http({"voices": ["adam", "", None, "a\nb", "v" * 201, "eve"]}), ["adam", "eve"]),
    (_http({"voices": "adam"}), []),
    (_http({"voices": ["adam"]}, "500 Internal Server Error"), []),
    (_http({"voices": [f"v{i}" for i in range(5000)]}), [f"v{i}" for i in range(sa.MAX_MODELS)]),
], ids=["kokoro", "plain", "not-a-list", "error", "too-many"])
async def test_voices(server, raw, voices):
    from backend.app.dashboard.routes import _voices_of_server

    server.answers["/v1/audio/voices"] = raw
    assert await _voices_of_server(server.url, "key") == voices
    assert "authorization: bearer key" in server.requests[0][1].lower()
    assert await _voices_of_server(server.url, None) == voices
    assert "authorization" not in server.requests[1][1].lower()


# -- the reader itself ---------------------------------------------------------


async def test_a_compressed_answer_counts_by_its_status_only(server):
    server.answers["*"] = _http(b"\x1f\x8b garbage", "200 OK", "Content-Encoding: gzip")
    async with sa.server_client() as client:
        answer = await sa.fetch(client, "GET", server.url, timeout=5)
    assert answer.status_code == 200
    for read in (answer.text, answer.json_object):
        with pytest.raises(sa.BadAnswer, match="compressed"):
            read()


async def test_the_limit_is_exact_and_redirects_are_not_followed(server):
    async with sa.server_client() as client:
        server.answers["*"] = _http(b"x" * 1000, "302 Found", "Location: /elsewhere")
        answer = await sa.fetch(client, "GET", server.url + "/a", timeout=5, max_bytes=1000)
        assert (answer.status_code, len(answer.body), len(server.requests)) == (302, 1000, 1)
        with pytest.raises(sa.BadAnswer, match="larger than 999 bytes"):
            await sa.fetch(client, "GET", server.url + "/a", timeout=5, max_bytes=999)


async def test_lines_are_split_across_pieces():
    async def pieces():
        for piece in (b"on", b"e\r\ntw", b"o\n\nthr", b"ee"):
            yield piece

    response = httpx.Response(200, content=pieces())
    assert [line async for line in sa.answer_lines(response)] == ["one", "two", "", "three"]
