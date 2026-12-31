############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_count_tokens.py: counting a request's tokens without answering it
#
############################################################

"""/v1/messages/count_tokens, and the count it shares with /v1/tokenize (2.9.149).

Requests over HTTP to the real addresses. The model servers are faked below the
HTTP client: ``world.asked`` is everything that would have gone over the
network. Database, registry and quota are faked. How the RPM limits treat these
addresses is tested in test_rpm_limits.py.
"""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.db.models import BackendEngine

COUNT = ("/v1/messages/count_tokens", "/anthropic/v1/messages/count_tokens")
HELLO = {"messages": [{"role": "user", "content": "Hello"}]}
IMAGE = "iVBORw0KGgo="
THOUGHT = "First I look at the map."


@pytest.fixture
def world(monkeypatch):
    from backend.app.api import anthropic_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.db import crud
    from backend.app.db.session import get_async_db
    from backend.app.services import inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    def server(number, engine):
        return NS(id=number, engine=engine, url=f"http://server-{number}", name=f"server-{number}")

    vllm, ollama = server(1, BackendEngine.VLLM), server(2, BackendEngine.OLLAMA)
    w = NS(app=app, asked=[], vllm=vllm, ollama=ollama, servers=[vllm], keep_reasoning=False)

    async def network(self, request):
        w.asked.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"count": 321, "max_model_len": 4096, "tokens": []})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)

    registry = MagicMock()
    registry.resolve_alias.side_effect = lambda m: ("org/Model" if m == "best" else m, None)
    registry.get_backends_with_model = AsyncMock(side_effect=lambda _model: w.servers)
    for module in (anthropic_api, v1_openai, inference):
        monkeypatch.setattr(module, "get_registry", lambda: registry)

    async def availability(_registry, model):
        return {"gone": anthropic_api.UNAVAILABLE, "never": "unknown"}.get(model, anthropic_api.AVAILABLE)

    for module in (anthropic_api, v1_openai):
        monkeypatch.setattr(module, "model_availability", availability)

    monkeypatch.setattr(crud, "get_models_for_backend", AsyncMock(side_effect=lambda _db, _id: [
        NS(name="org/model", context_length=4096, reasoning_history_override=w.keep_reasoning)]))
    monkeypatch.setattr(inference, "_get_reasoning_history_overrides",
                        AsyncMock(side_effect=lambda: {"org/model": {w.keep_reasoning}}))
    w.recorded = AsyncMock()
    for name in ("create_request", "update_quota_usage", "incr_quota_redis"):
        monkeypatch.setattr(crud, name, w.recorded)
    w.quota = AsyncMock()
    monkeypatch.setattr(inference.InferenceService, "_check_quota", w.quota)
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: AsyncMock())

    async def post(path, body, **kw):
        kw = {"content": body} if isinstance(body, str) else {"json": body}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            return await client.post(path, **kw)

    w.post = post
    return w


@pytest.mark.parametrize("path", COUNT)
async def test_everything_the_model_would_read_is_counted(world, path):
    r = await world.post(path + "?beta=true", {
        "model": "org/Model",
        "system": [{"type": "text", "text": "Be brief."}],
        "tools": [{"name": "get_weather", "description": "The weather", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": IMAGE}}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"x": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "Sunny"}]},
        ],
    })
    assert (r.status_code, r.json()) == (200, {"input_tokens": 321})
    [(url, sent)] = world.asked  # one call, and none for an answer
    assert url == "http://server-1/tokenize"
    assert sent["model"] == "org/Model"
    text = json.dumps(sent)
    for part in ("Be brief.", "get_weather", "The weather", "What is this?", IMAGE, "Sunny"):
        assert part in text, part


async def test_nothing_is_recorded_or_charged(world):
    assert (await world.post(COUNT[0], {"model": "org/Model", **HELLO})).status_code == 200
    world.recorded.assert_not_awaited()
    world.quota.assert_awaited_once()


@pytest.mark.parametrize("path,number", [(COUNT[0], "input_tokens"), ("/v1/tokenize", "count")])
class TestBothCounters:
    async def test_the_model_server_is_asked_for_the_real_name_not_the_alias(self, world, path, number):
        r = await world.post(path, {"model": "best", **HELLO})
        assert r.json()[number] == 321
        assert [sent["model"] for _, sent in world.asked] == ["org/Model"]
        assert world.quota.await_args.kwargs["model"] == "org/Model"

    async def test_a_vllm_server_is_preferred_because_it_counts_exactly(self, world, path, number):
        world.servers = [world.ollama, world.vllm]
        r = await world.post(path, {"model": "org/Model", **HELLO})
        assert r.json()[number] == 321
        assert [url for url, _ in world.asked] == ["http://server-1/tokenize"]

    async def test_a_model_on_ollama_gets_an_estimate(self, world, path, number):
        world.servers = [world.ollama]
        r = await world.post(path, {"model": "org/Model", **HELLO})
        assert r.status_code == 200 and 0 < r.json()[number] < 50
        assert world.asked == []

    @pytest.mark.parametrize("keep", [True, False])
    async def test_earlier_reasoning_counts_only_if_the_model_gets_it(self, world, path, number, keep):
        world.keep_reasoning = keep
        earlier = ({"content": [{"type": "thinking", "thinking": THOUGHT, "signature": "s"}, {"type": "text", "text": "Left."}]}
                   if path == COUNT[0] else {"content": "Left.", "reasoning_content": THOUGHT})
        await world.post(path, {"model": "org/Model", "messages": [
            {"role": "user", "content": "Where?"}, {"role": "assistant", **earlier}, {"role": "user", "content": "Why?"}]})
        [(_, sent)] = world.asked
        assert (THOUGHT in json.dumps(sent)) is keep

    async def test_a_very_long_input_is_refused(self, world, path, number, monkeypatch):
        from backend.app.settings import get_settings

        monkeypatch.setattr(get_settings(), "tokenize_max_input_chars", 4)
        r = await world.post(path, {"model": "org/Model", **HELLO})
        assert (r.status_code, r.json()) == (413, {"detail": "Input too large to tokenize"})
        assert world.asked == []

    async def test_the_last_server_went_down_a_moment_ago(self, world, path, number):
        world.servers = []
        assert (await world.post(path, {"model": "org/Model", **HELLO})).status_code == 503


@pytest.mark.parametrize("path", [*COUNT, "/v1/messages"])
class TestErrors:
    @pytest.mark.parametrize("model,code,kind", [("gone", 503, "overloaded_error"), ("never", 404, "not_found_error")])
    async def test_a_model_no_server_has(self, world, path, model, code, kind):
        r = await world.post(path, {"model": model, "max_tokens": 5, **HELLO})
        assert r.status_code == code
        assert r.json()["type"] == "error" and r.json()["error"]["type"] == kind
        assert model in r.json()["error"]["message"]
        assert ("Retry-After" in r.headers) is (code == 503)
        world.quota.assert_not_awaited()

    @pytest.mark.parametrize("body,words", [
        ("{", "Invalid JSON body"), ([], "Invalid request format"), (HELLO, "Invalid request format"),
        ({"model": "org/Model", "messages": [{"content": "no role"}]}, "Invalid request format"),
    ])
    async def test_a_request_that_cannot_be_read(self, world, path, body, words):
        r = await world.post(path, body)
        assert r.status_code == 400 and r.json()["detail"].startswith(words)
        assert world.asked == []

    async def test_an_api_key_is_required(self, world, path):
        from backend.app.api.auth import authenticate_request

        del world.app.dependency_overrides[authenticate_request]
        assert (await world.post(path, {"model": "org/Model", **HELLO})).status_code == 401
