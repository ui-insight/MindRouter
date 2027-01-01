############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_ollama_embeddings.py: Tests for embeddings from Ollama
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Embeddings of models on an Ollama server. Requests over HTTP to the real
addresses, through the real retry, reading and recording. The model server is
faked after a real Ollama 0.40.26: what it answers to one text, a list, an empty
text and a text that is too long."""

import base64
import json
import struct
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.db.models import BackendEngine, Modality
from backend.app.tests.unit.test_ollama_context_size import _show, discover  # noqa: F401

OLLAMA, VLLM = BackendEngine.OLLAMA, BackendEngine.VLLM
GUESSED = 777
TOO_LONG = "word " * 300


def vector(text, size=4):
    """A different one for each text."""
    return [round(len(text) + k / 8, 3) for k in range(size)]


def an_ollama(body):
    """Status and answer of Ollama's /api/embed."""
    texts, one = body["input"], isinstance(body["input"], str)
    if not texts:
        return 200, {"model": body["model"], "embeddings": []}
    texts = [texts] if one else texts
    if any(len(t.split()) > 256 for t in texts):
        if not body.get("truncate", True):
            return 400, {"error": "the input length exceeds the context length"}
        texts = [" ".join(t.split()[:256]) for t in texts]
    return 200, {
        "model": body["model"], "embeddings": [vector(t, body.get("dimensions") or 4) for t in texts],
        "total_duration": 5, "load_duration": 1, "prompt_eval_count": sum(len(t.split()) + 2 for t in texts),
    }


@pytest.fixture
def world(monkeypatch):
    from backend.app.api import ollama_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.core import redis_client
    from backend.app.db import crud, session
    from backend.app.db.session import get_async_db
    from backend.app.services import dlp_worker, inference
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), "secret_key", "k3" * 24)  # importing main starts the app
    from backend.app.main import app

    w = NS(engine=OLLAMA, server=an_ollama, sent=[], row={}, failed=[], gate=[], servers=0)

    async def completed(_db, _id, *, prompt_tokens, completion_tokens, tokens_estimated, backend_id):
        w.row.update(prompt=prompt_tokens, answer=completion_tokens, estimated=tokens_estimated, server=backend_id)

    async def quota(_db, _user, tokens):
        w.row["quota"] = tokens

    async def failed(_db, _id, **kw):
        w.failed.append(kw["error_message"])

    @asynccontextmanager
    async def a_session():
        yield AsyncMock()

    w.scheduler = MagicMock(on_job_completed=AsyncMock(), on_job_failed=AsyncMock())
    w.scheduler.create_job_from_embedding_request.return_value = NS(
        model="m", estimated_prompt_tokens=GUESSED, estimated_completion_tokens=0)
    w.registry = MagicMock(
        report_live_success=AsyncMock(), report_live_failure=AsyncMock(), latency_tracker=AsyncMock())
    w.registry.resolve_alias.side_effect = lambda m: (m, None)
    monkeypatch.setattr(inference, "get_registry", lambda: w.registry)
    monkeypatch.setattr(inference, "get_scheduler", lambda: w.scheduler)
    monkeypatch.setattr(inference, "_isolated_db_session", a_session)
    monkeypatch.setattr(inference, "_record_key_use", MagicMock())
    monkeypatch.setattr(session, "get_async_db_context", a_session)
    monkeypatch.setattr(redis_client, "incr_cluster_tokens", AsyncMock())
    monkeypatch.setattr(dlp_worker, "enqueue_for_dlp", AsyncMock())
    for name, value in dict(
        get_config_json=AsyncMock(side_effect=lambda _db, key, default=None: default),
        create_request=AsyncMock(return_value=NS(
            id=1, request_uuid="req-1", user_id=1, api_key_id=1, is_streaming=False)),
        update_request_completed=completed, update_quota_usage=quota, update_request_failed=failed,
        create_response=AsyncMock(), incr_quota_redis=AsyncMock(), mark_model_loaded=AsyncMock(),
    ).items():
        monkeypatch.setattr(crud, name, value)
    for name in ("apply_reasoning_history_policy", "apply_reasoning_policy", "apply_sampling_policy"):
        monkeypatch.setattr(inference, name, AsyncMock())

    async def route(self, job, *_a, **_kw):
        w.servers += 1
        job.assigned_backend_id = w.servers
        return NS(id=w.servers, engine=w.engine, url=f"http://server-{w.servers}"), None

    def answer(request):
        body = json.loads(request.content)
        w.sent.append((request.url.path, body))
        status, said = w.server(body)
        return httpx.Response(status, json=said)

    async def gate(self, _request, *_a, endpoint, **_kw):
        w.gate.append(endpoint)

    async def write(self, _id, attempt, _path, isolated=False, fallback=None):
        await attempt()

    for name, value in dict(
        _check_quota=AsyncMock(), enforce_prompt_dlp=gate, _response_inline_plan=AsyncMock(return_value=None),
        _route_request=route, _run_completion_db=write,
        _make_inference_client=lambda self, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    ).items():
        monkeypatch.setattr(inference.InferenceService, name, value)
    for module in (v1_openai, ollama_api):
        monkeypatch.setattr(module, "get_registry", lambda: w.registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: AsyncMock())

    async def ask(path, status=200, **body):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            r = await client.post(path, json={"model": "m", **body})
        assert r.status_code == status, r.text
        return r.json()

    w.ask = ask
    return w


TEXTS = ["a", "two words", "three more words"]


async def test_every_text_of_a_list_gets_its_own_embedding(world):
    """Before 2.9.151 only the first text was sent, and the answer had one row."""
    answer = await world.ask("/v1/embeddings", input=TEXTS)
    assert answer["data"] == [
        {"object": "embedding", "embedding": vector(t), "index": i} for i, t in enumerate(TEXTS)]
    assert (answer["object"], answer["model"]) == ("list", "m")
    assert world.sent == [("/api/embed", {"model": "m", "input": TEXTS, "truncate": False})]


async def test_the_servers_count_is_recorded_and_answered(world):
    """The old address of Ollama had no count: the tokens were a guess."""
    answer = await world.ask("/v1/embeddings", input=TEXTS)
    assert answer["usage"]["prompt_tokens"] == answer["usage"]["total_tokens"] == 12
    assert world.row == {"prompt": 12, "answer": 0, "estimated": False, "server": 1, "quota": 12}


@pytest.mark.parametrize("count", [None, -1, 10**20, True, "7", 1.5e300])
async def test_a_count_that_cannot_be_fails_nothing(world, count):
    world.server = lambda body: (200, {**an_ollama(body)[1], "prompt_eval_count": count})
    answer = await world.ask("/v1/embeddings", input=["a"])
    assert answer["usage"]["prompt_tokens"] == 0
    assert (world.row["prompt"], world.row["estimated"]) == (GUESSED, True)


async def test_one_text(world):
    answer = await world.ask("/v1/embeddings", input="two words")
    assert [row["embedding"] for row in answer["data"]] == [vector("two words")]
    assert world.sent[0][1]["input"] == "two words"


async def test_an_empty_text_keeps_its_row(world):
    """Ollama has no embedding for it. The client still gets a row, as before."""
    answer = await world.ask("/v1/embeddings", input="")
    assert answer["data"] == [{"object": "embedding", "embedding": [], "index": 0}]


async def test_an_empty_list_has_no_rows(world):
    assert (await world.ask("/v1/embeddings", input=[]))["data"] == []


async def test_the_dimensions_are_passed_on(world):
    answer = await world.ask("/v1/embeddings", input=["a"], dimensions=2)
    assert len(answer["data"][0]["embedding"]) == 2


async def test_base64_is_what_openai_sends(world):
    """OpenAI's Python client asks for it by default."""
    answer = await world.ask("/v1/embeddings", input=TEXTS, encoding_format="base64")
    for row, text in zip(answer["data"], TEXTS, strict=True):
        assert list(struct.unpack("<4f", base64.b64decode(row["embedding"]))) == vector(text)


async def test_a_long_list_is_sent_in_groups(world):
    """Ollama works on all texts of a request at once: a real one failed with one list
    of 3,000, and with 16 lists of 1,000 at the same moment."""
    texts = [f"{'x' * (n % 7)} {n}" for n in range(250)]
    answer = await world.ask("/v1/embeddings", input=texts)
    assert [len(body["input"]) for _, body in world.sent] == [100, 100, 50]
    assert answer["data"] == [
        {"object": "embedding", "embedding": vector(t), "index": i} for i, t in enumerate(texts)]
    assert answer["usage"]["prompt_tokens"] == world.row["prompt"] == sum(len(t.split()) + 2 for t in texts)


async def test_the_sum_of_the_groups_fits_its_column(world):
    world.server = lambda body: (200, {**an_ollama(body)[1], "prompt_eval_count": 2**30 - 1})
    await world.ask("/v1/embeddings", input=["a"] * 201)
    assert (len(world.sent), world.row["prompt"]) == (3, 2**30 - 1)


# -- a text that is too long --------------------------------------------------

@pytest.mark.parametrize("path,field", [
    ("/v1/embeddings", "input"), ("/api/embeddings", "prompt"), ("/api/embeddings", "input")])
async def test_a_text_that_is_too_long_is_an_error_and_not_cut(world, path, field):
    body = {field: ["a", TOO_LONG] if field == "input" else TOO_LONG}
    answer = await world.ask(path, status=400, **body)
    assert "exceeds the context length" in json.dumps(answer)
    assert len(world.sent) == 1  # no other server is asked
    world.registry.report_live_failure.assert_not_awaited()  # and this one is not to blame
    assert world.failed and not world.row


@pytest.mark.parametrize("more,cut", [({}, True), ({"truncate": None}, True), ({"truncate": True}, True), ({"truncate": False}, False)])
async def test_api_embed_cuts_it_unless_told_not_to(world, more, cut):
    """Ollama's own rule for this address."""
    answer = await world.ask("/api/embed", status=200 if cut else 400, input=TOO_LONG, **more)
    assert world.sent[0][1]["truncate"] is cut
    if cut:
        assert (len(answer["embeddings"]), answer["prompt_eval_count"]) == (1, 258)


# -- /api/embed and /api/embeddings -------------------------------------------

@pytest.mark.parametrize("engine", [OLLAMA, VLLM])
@pytest.mark.parametrize("texts", ["two words", ["two words"], TEXTS])
async def test_api_embed_answers_as_ollama_does(world, engine, texts):
    world.engine = engine
    rows = [texts] if isinstance(texts, str) else texts
    if engine is VLLM:
        world.server = lambda body: (200, {
            "object": "list", "model": "m", "usage": {"prompt_tokens": 12, "total_tokens": 12},
            "data": [{"object": "embedding", "index": i, "embedding": vector(t)} for i, t in enumerate(rows)]})
    answer = await world.ask("/api/embed", input=texts, dimensions=4)
    count = 12 if engine is VLLM else sum(len(t.split()) + 2 for t in rows)
    assert answer == {"model": "m", "embeddings": [vector(t) for t in rows], "prompt_eval_count": count}
    path, body = world.sent[0]
    assert path == ("/v1/embeddings" if engine is VLLM else "/api/embed")
    assert (body["input"], body["dimensions"], "truncate" in body) == (texts, 4, engine is OLLAMA)


@pytest.mark.parametrize("body", [{}, {"input": None}, {"input": []}, {"prompt": "x"}])
async def test_api_embed_without_a_text(world, body):
    assert await world.ask("/api/embed", **body) == {"model": "m", "embeddings": [], "prompt_eval_count": 0}
    assert world.sent == []


async def test_api_embed_with_an_empty_text(world):
    assert (await world.ask("/api/embed", input=""))["embeddings"] == []


@pytest.mark.parametrize("body", [
    {"input": [1, 2]}, {"input": [["a"]]}, {"input": {"a": 1}}, {"input": "a", "truncate": "x"}, {"input": "a", "dimensions": "x"}])
async def test_api_embed_refuses_what_ollama_refuses(world, body):
    await world.ask("/api/embed", status=400, **body)
    assert world.sent == []


async def test_api_embeddings_keeps_its_answers(world):
    assert await world.ask("/api/embeddings", prompt="a") == {"embedding": vector("a")}
    assert await world.ask("/api/embeddings", prompt="") == {"embedding": []}
    answer = await world.ask("/api/embeddings", input=TEXTS)
    assert answer == {"model": "m", "embeddings": [vector(t) for t in TEXTS], "prompt_eval_count": 12}


async def test_the_dlp_gate_is_told_the_address(world):
    await world.ask("/api/embed", input="a")
    await world.ask("/api/embeddings", prompt="a")
    assert world.gate == ["/api/embed", "/api/embeddings"]


# -- a server that fails or answers wrongly -----------------------------------

PROCESS_ENDED = 'do embedding request: Post "http://127.0.0.1:41234/v1/embeddings": EOF'


@pytest.mark.parametrize("said", [
    PROCESS_ENDED, "server not responding", "connection refused", "no slots available after 10 retries",
    "llama-server process no longer running: unknown error: task id = 72, error: input (602 tokens) is too large to process",
    "error reading embed response: unexpected EOF",
    'Post "http://127.0.0.1:31474/tokenize": dial tcp 127.0.0.1:31474: connect: operation timed out'])
@pytest.mark.parametrize("group", [1, 2])
async def test_ollamas_own_fault_goes_to_another_server(world, said, group):
    """It says 400 for these too. The client did nothing wrong."""
    world.server = lambda body: an_ollama(body) if world.servers > 1 or len(world.sent) < group else (400, {"error": said})
    texts = ["a"] * 150
    answer = await world.ask("/v1/embeddings", input=texts)
    assert (len(answer["data"]), world.row["server"], len(world.sent)) == (150, 2, group + 2)
    world.registry.report_live_failure.assert_awaited_once_with(1)
    world.scheduler.on_job_failed.assert_awaited_once()


@pytest.mark.parametrize("said", [
    "the input length exceeds the context length", "input length exceeds maximum context length",
    "input exceeds maximum context length", "input after truncation exceeds maximum context length",
    "dimensions 9999 exceeds embedding length 384", "dimensions 5 not supported by this model; valid values are [128 256]",
    "json: cannot unmarshal number 9223372036854775808 into Go struct field EmbedRequest.dimensions of type int",
    "Input content cannot be empty", "something new"])
async def test_the_clients_fault_stays_with_the_client(world, said):
    """In the words of Ollama 0.2.6 to 0.40.26. Counted against the server, three
    such requests would take it away from everybody."""
    world.server = lambda body: (400, {"error": said})
    assert said in json.dumps(await world.ask("/v1/embeddings", status=400, input=["a"]))
    assert len(world.sent) == 1
    world.registry.report_live_failure.assert_not_awaited()


@pytest.mark.parametrize("vectors", [None, [], [[1.0]], [[1.0]] * 4])
async def test_not_one_embedding_for_each_text_is_never_passed_on(world, vectors):
    """Which text would an embedding belong to?"""
    world.server = lambda body: (200, {"model": "m", "embeddings": vectors})
    answer = await world.ask("/v1/embeddings", status=502, input=TEXTS)
    assert f"{len(vectors or [])} embeddings for 3 texts" in json.dumps(answer)
    assert not world.row and len(world.failed) == 1
    assert len(world.sent) == 1
    world.registry.report_live_failure.assert_not_awaited()  # its other models still work
    world.scheduler.on_job_failed.assert_awaited_once()  # the slot is free again


@pytest.mark.parametrize("vectors", [
    [None, None], [[], []], [[1.0], []], [[1.0], [None]], [[1.0], ["x"]], [[1.0], "x"], [1.0, 2.0],
    [[1.0], {"a": 1}], [[1.0], [1e300]], {"a": 1, "b": 2}, "ab", 5])
@pytest.mark.parametrize("encoding", ["float", "base64"])
async def test_what_is_not_an_embedding_is_never_passed_on(world, vectors, encoding):
    world.server = lambda body: (200, {"model": "m", "embeddings": vectors})
    answer = await world.ask("/v1/embeddings", status=502, input=["a", "b"], encoding_format=encoding)
    assert "The model server returned" in json.dumps(answer)
    assert not world.row and len(world.failed) == 1


# -- which models are embedding models ----------------------------------------

@pytest.mark.parametrize("name,capabilities,want", [
    ("bge-m3:latest", ["embedding"], Modality.EMBEDDING),
    ("all-minilm:latest", ["embedding"], Modality.EMBEDDING),
    ("nomic-embed-text:latest", None, Modality.EMBEDDING),
    ("qwen3:8b", ["completion", "tools"], Modality.CHAT),
    ("bge-reranker-v2-m3:latest", ["embedding"], Modality.RERANKING),
    ("some-model:latest", ["embedding", "vision"], Modality.EMBEDDING),
    ("llava:7b", ["completion", "vision"], Modality.MULTIMODAL),
    ("old-model:latest", None, Modality.CHAT),
])
def test_ollama_says_which_models_make_embeddings(name, capabilities, want):
    """By name alone "bge-m3" was a chat model, and no server would do for it."""
    from backend.app.core.telemetry.models import ModelInfo
    from backend.app.core.telemetry.registry import text_modality

    model = ModelInfo(name=name, capabilities=capabilities, supports_multimodal="vision" in (capabilities or []))
    assert text_modality(model) is want


@pytest.mark.parametrize("capabilities,want", [
    (["embedding"], Modality.EMBEDDING), (["embedding", "vision"], Modality.EMBEDDING), (["completion"], Modality.CHAT)])
async def test_discovery_saves_the_kind(discover, capabilities, want):
    assert (await discover(512, {**_show(512), "capabilities": capabilities})).modality is want
