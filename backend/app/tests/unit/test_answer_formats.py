############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_answer_formats.py: Tests for the formats of the answers
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""/v1/completions answers in OpenAI's text completion format; /api/embeddings,
/api/generate and /api/chat in Ollama's. Requests over HTTP to the real
addresses. Everything around the answer is faked: login, database, quota, DLP
gate, scheduler, and what a model server returned. The tests of /api/generate
and /api/chat also run the real reading of a model server's stream."""

import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

USAGE = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5, "is_estimated": False}
HEAD = {"id": "x", "created": 7, "model": "m"}


@pytest.fixture
async def gateway(monkeypatch):
    from backend.app.api import ollama_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.db import crud
    from backend.app.db.session import get_async_db
    from backend.app.services import inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    g = NS(answer=None, chunks=[], completed=[])
    db = AsyncMock()
    registry = MagicMock()
    registry.resolve_alias.side_effect = lambda m: (m, None)
    monkeypatch.setattr(crud, "get_config_json", AsyncMock(side_effect=lambda _db, key, default=None: default))
    monkeypatch.setattr(crud, "create_request", AsyncMock(return_value=NS(
        id=1, request_uuid="req-1", user_id=1, api_key_id=1)))
    monkeypatch.setattr(inference, "get_registry", lambda: registry)
    monkeypatch.setattr(inference, "get_scheduler", MagicMock())

    async def proxy(self, *_a, **_kw):
        return g.answer, NS(id=1)

    async def proxy_stream(self, *_a, **_kw):
        for chunk in g.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk, NS(id=1)

    async def complete(self, _row, _backend, response, _job, **_kw):
        g.completed.append(json.loads(json.dumps(response)))

    async def complete_stream(self, _ids, _backend, content, _count, _job, **kw):
        g.completed.append((content, kw["finish_reason"], kw.get("usage")))

    service = inference.InferenceService
    monkeypatch.setattr(service, "_check_quota", AsyncMock())
    monkeypatch.setattr(service, "enforce_prompt_dlp", AsyncMock())
    monkeypatch.setattr(service, "_proxy_with_retry", proxy)
    monkeypatch.setattr(service, "_proxy_stream_with_retry", proxy_stream)
    monkeypatch.setattr(service, "_complete_request", complete)
    monkeypatch.setattr(service, "_complete_streaming_request", complete_stream)
    monkeypatch.setattr(service, "_fail_request", AsyncMock())
    for module in (v1_openai, ollama_api):
        monkeypatch.setattr(module, "get_registry", lambda: registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: db)

    async def post(path, **body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            r = await client.post(path, json={"model": "m", **body})
            assert r.status_code == 200, r.text
            return r

    g.post = post
    return g


def _chat(*messages, finish="stop"):
    return {**HEAD, "object": "chat.completion", "usage": USAGE, "choices": [
        {"index": i, "message": {"role": "assistant", **m}, "finish_reason": finish} for i, m in enumerate(messages)]}


def _chunk(delta, finish=None, **more):
    choice = {"index": 0, "delta": delta, **({"finish_reason": finish} if finish else {})}
    return {**HEAD, "object": "chat.completion.chunk", "choices": [choice], **more}


def _text(text, finish=None, index=0, **more):
    return {"text": text, "index": index, "logprobs": None, "finish_reason": finish, **more}


def _events(r):
    lines = [line for line in r.text.split("\n") if line]
    assert all(line.startswith("data: ") for line in lines) and lines[-1] == "data: [DONE]"
    return [json.loads(line[6:]) for line in lines[:-1]]


# -- /v1/completions ----------------------------------------------------------

async def test_a_completion_is_a_text_completion(gateway):
    gateway.answer = _chat({"content": "four"}, finish="length")
    r = await gateway.post("/v1/completions", prompt="one two three")
    assert r.json() == {**HEAD, "object": "text_completion", "usage": USAGE, "choices": [_text("four", "length")]}


async def test_every_choice_is_returned(gateway):
    gateway.answer = _chat({"content": "a"}, {"content": "b"})
    r = await gateway.post("/v1/completions", prompt="p", n=2)
    assert r.json()["choices"] == [_text("a", "stop"), _text("b", "stop", index=1)]


async def test_text_is_a_string_when_the_model_only_reasoned(gateway):
    gateway.answer = _chat({"content": None, "reasoning_content": "hm"}, finish="length")
    r = await gateway.post("/v1/completions", prompt="p")
    assert r.json()["choices"] == [_text("", "length", reasoning_content="hm")]


async def test_the_record_still_gets_the_chat_answer(gateway):
    """Token counts, the stored answer and the response scan read this one."""
    gateway.answer = _chat({"content": "four"})
    await gateway.post("/v1/completions", prompt="p")
    assert gateway.completed == [_chat({"content": "four"})]


async def test_a_streamed_completion_has_the_same_format(gateway):
    gateway.chunks = [
        _chunk({"role": "assistant", "content": ""}), _chunk({"reasoning_content": "hm"}),
        _chunk({"content": "fo"}), _chunk({"content": "ur"}, finish="stop"),
        {**HEAD, "object": "chat.completion.chunk", "choices": [], "usage": USAGE},
    ]
    events = _events(await gateway.post("/v1/completions", prompt="p", stream=True))
    assert events == [{**HEAD, "object": "text_completion", "choices": [choice]} for choice in (
        _text(""), _text("", reasoning_content="hm"), _text("fo"), _text("ur", "stop"))]
    (content, finish, usage), = gateway.completed
    assert (content, finish, usage.completion_tokens) == ("four", "stop", 2)


async def test_a_streamed_completion_from_an_ollama_server(gateway):
    """These chunks are models, not dicts, and the last one has text and usage."""
    from backend.app.core.canonical_schemas import CanonicalStreamChunk

    gateway.chunks = [CanonicalStreamChunk(**_chunk({"role": "assistant", "content": "fo"})),
                      CanonicalStreamChunk(**_chunk({"content": "ur"}, finish="stop", usage=USAGE))]
    first, last = _events(await gateway.post("/v1/completions", prompt="p", stream=True))
    assert first == {**HEAD, "object": "text_completion", "choices": [_text("fo")]}
    assert last == {**HEAD, "object": "text_completion", "choices": [_text("ur", "stop")], "usage": USAGE}


async def test_an_error_in_a_stream_is_passed_on(gateway):
    from fastapi import HTTPException

    gateway.chunks = [_chunk({"content": "fo"}), HTTPException(status_code=400, detail="too long")]
    text, error = _events(await gateway.post("/v1/completions", prompt="p", stream=True))
    assert text["choices"] == [_text("fo")]
    assert error == {"error": {"message": "too long", "type": "backend_error", "code": 400}}


async def test_chat_completions_stay_as_they_are(gateway):
    gateway.answer, messages = _chat({"content": "four"}), [{"role": "user", "content": "p"}]
    assert (await gateway.post("/v1/chat/completions", messages=messages)).json() == gateway.answer
    gateway.chunks = [_chunk({"role": "assistant", "content": ""}), _chunk({"content": "four"}, finish="stop")]
    assert _events(await gateway.post("/v1/chat/completions", messages=messages, stream=True)) == gateway.chunks


# -- /api/embeddings ----------------------------------------------------------

def _embeddings(*rows):
    return {"object": "list", "model": "m", "usage": USAGE,
            "data": [{"object": "embedding", "index": i, "embedding": e} for i, e in rows]}


@pytest.mark.parametrize("field", ["prompt", "input"])
async def test_one_text_gets_one_embedding(gateway, field):
    gateway.answer = _embeddings((0, [0.1, 0.2]))
    r = await gateway.post("/api/embeddings", **{field: "hello"})
    assert r.json() == {"embedding": [0.1, 0.2]}
    assert gateway.completed == [gateway.answer]


@pytest.mark.parametrize("texts", [["a", "b"], ["a"]])
async def test_a_list_gets_all_embeddings_in_order(gateway, texts):
    rows = [(i, [float(i)]) for i in range(len(texts))]
    gateway.answer = _embeddings(*reversed(rows))
    r = await gateway.post("/api/embeddings", input=texts)
    assert r.json() == {"model": "m", "embeddings": [e for _, e in rows], "prompt_eval_count": 3}


@pytest.mark.parametrize("name,want", [("served-name", "served-name"), ("", "m")])
async def test_the_model_of_a_list_is_the_servers_or_the_requested_one(gateway, name, want):
    gateway.answer = {**_embeddings((0, [0.1])), "model": name}
    assert (await gateway.post("/api/embeddings", input=["a"])).json()["model"] == want


async def test_no_embedding_is_an_empty_list(gateway):
    gateway.answer = _embeddings()
    assert (await gateway.post("/api/embeddings", prompt="a")).json() == {"embedding": []}


@pytest.mark.parametrize("more", [{}, {"prompt": ""}])
async def test_an_empty_list_gets_an_empty_list(gateway, more):
    """Nothing to embed: no model server is asked, but the limits still count."""
    from backend.app.services.inference import InferenceService

    gateway.answer = _embeddings((0, [0.1]))
    r = await gateway.post("/api/embeddings", input=[], **more)
    assert r.json() == {"model": "m", "embeddings": [], "prompt_eval_count": 0}
    assert gateway.completed == []
    InferenceService._check_quota.assert_awaited_once()


async def test_an_empty_input_beside_a_prompt_uses_the_prompt(gateway):
    gateway.answer = _embeddings((0, [0.1]))
    assert (await gateway.post("/api/embeddings", input=[], prompt="a")).json() == {"embedding": [0.1]}


async def test_an_empty_text_is_still_one_text(gateway):
    gateway.answer = _embeddings((0, [0.1]))
    assert (await gateway.post("/api/embeddings", input="")).json() == {"embedding": [0.1]}


async def test_v1_embeddings_stay_as_they_are(gateway):
    gateway.answer = _embeddings((0, [0.1]), (1, [0.2]))
    assert (await gateway.post("/v1/embeddings", input=["a", "b"])).json() == gateway.answer


# -- /api/generate and /api/chat ----------------------------------------------

OLLAMA_LINES = [
    {"model": "m", "created_at": "t", "message": {"role": "assistant", "content": "", "thinking": "hm"}, "done": False},
    {"model": "m", "created_at": "t", "message": {"role": "assistant", "content": "four"}, "done": False},
    {"model": "m", "created_at": "t", "message": {"role": "assistant", "content": ""}, "done": True,
     "done_reason": "stop", "prompt_eval_count": 3, "eval_count": 2},
]


def _sse(*chunks, done=True):
    return "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + ("data: [DONE]\n\n" if done else "")


VLLM = [_chunk({"role": "assistant", "content": ""}), _chunk({"content": "fo"}), _chunk({"content": "ur"}, finish="length"),
        {**HEAD, "object": "chat.completion.chunk", "choices": [], "usage": USAGE}]
LAST = {"model": "m", "done": True, "done_reason": "length", "prompt_eval_count": 3, "eval_count": 2}


@pytest.fixture
def server(gateway, monkeypatch):
    """The real reading of a model server's stream: set its engine and what it sends."""
    from contextlib import asynccontextmanager

    from backend.app.services.inference import InferenceService

    @asynccontextmanager
    async def body(self, _url, _payload):
        async def pieces():
            yield gateway.body.encode()
        yield pieces()

    async def proxy_stream(self, request, _job, _user, proxy_fn):
        backend = NS(id=1, engine=gateway.engine, url="http://b")
        async for chunk in getattr(self, proxy_fn)(request, backend):
            yield chunk, backend

    monkeypatch.setattr(InferenceService, "_backend_stream", body)
    monkeypatch.setattr(InferenceService, "_proxy_stream_with_retry", proxy_stream)

    async def lines(engine, body, path):
        gateway.engine, gateway.body = engine, body
        ask = {"prompt": "p"} if path == "/api/generate" else {"messages": [{"role": "user", "content": "p"}]}
        return [json.loads(line) for line in (await gateway.post(path, **ask)).text.split("\n") if line]

    return lines


def _generate_line(line):
    message = line["message"]
    more = {"thinking": message["thinking"]} if "thinking" in message else {}
    return {**{k: v for k, v in line.items() if k != "message"}, "response": message["content"], **more}


async def test_generate_from_an_ollama_server(server):
    from backend.app.db.models import BackendEngine

    body = "".join(json.dumps(line) + "\n" for line in OLLAMA_LINES)
    assert await server(BackendEngine.OLLAMA, body, "/api/chat") == OLLAMA_LINES
    assert await server(BackendEngine.OLLAMA, body, "/api/generate") == [_generate_line(line) for line in OLLAMA_LINES]


async def test_a_vllm_stream_ends_with_one_complete_line(server, gateway):
    from backend.app.db.models import BackendEngine

    want = [{"model": "m", "message": {"role": "assistant", "content": text}, "done": False} for text in ("", "fo", "ur")]
    want.append({**LAST, "message": {"role": "assistant", "content": ""}})
    assert await server(BackendEngine.VLLM, _sse(*VLLM), "/api/chat") == want
    assert await server(BackendEngine.VLLM, _sse(*VLLM), "/api/generate") == [_generate_line(line) for line in want]
    assert [(text, finish) for text, finish, _ in gateway.completed] == [("four", "length")] * 2


@pytest.mark.parametrize("sent,want", [
    (_sse(*VLLM[:3]), [("length", None)]),               # no token counts
    (_sse(*VLLM[:2]), [("stop", None)]),                 # no reason
    (_sse(*VLLM, done=False), [("length", 2)]),          # closed before [DONE]
])
async def test_the_last_line_when_something_is_missing(server, sent, want):
    from backend.app.db.models import BackendEngine

    lines = await server(BackendEngine.VLLM, sent, "/api/generate")
    assert [(line["done_reason"], line.get("eval_count")) for line in lines if line["done"]] == want
    assert "".join(line["response"] for line in lines) in ("four", "fo")


async def test_a_stream_that_breaks_off_ends_with_an_error(server):
    from backend.app.core.text_stream import BackendStreamError
    from backend.app.db.models import BackendEngine

    with pytest.raises(BackendStreamError, match="before the answer was complete"):
        await server(BackendEngine.VLLM, _sse(*VLLM[:2], done=False), "/api/generate")


async def test_a_complete_generate_answer(gateway):
    gateway.answer = {"model": "m", "message": {"role": "assistant", "content": "four", "thinking": "hm"}, "done": True}
    r = await gateway.post("/api/generate", prompt="p", stream=False)
    assert r.json() == {"model": "m", "done": True, "response": "four", "thinking": "hm"}
