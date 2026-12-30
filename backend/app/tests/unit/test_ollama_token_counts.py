############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_ollama_token_counts.py: tokens recorded for /api/chat and /api/generate
#
############################################################

"""Requests on /api/chat and /api/generate are recorded with the token counts
of the model server, never with an estimate (2.9.145).

The counts were in the answer all along, but not where the record looked for
them. A whole answer was charged with the length limit of the request, or 1000
tokens, and a streamed one by its visible characters, without its reasoning.
For the same cause the text of a whole answer was missing in the audit log.

Requests over HTTP to the real addresses. The model servers are faked at the
HTTP level. The real code reads the counts and writes the record; login,
database, scheduler, quota check and the choice of a server are faked. The
estimates have values that no server reports here.
"""

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.app.db.models import BackendEngine

VLLM, OLLAMA = BackendEngine.VLLM, BackendEngine.OLLAMA
GUESSED_PROMPT, GUESSED_ANSWER, GUESSED_TEXT = 777, 8888, 999
PATHS = ("/api/chat", "/api/generate")
COUNTS = {"prompt_eval_count": 12, "eval_count": 34}
REAL = {"prompt": 12, "answer": 34, "estimated": False, "quota": 46, "released": 46}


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

    w = NS(engine=OLLAMA, answer=None, records=[], warnings=[], live=[], failed=[], stored=[], last_resort=False)
    record = {}

    async def completed(_db, _id, *, prompt_tokens, completion_tokens, tokens_estimated, backend_id):
        record.update(prompt=prompt_tokens, answer=completion_tokens, estimated=tokens_estimated)

    async def quota(_db, _user, tokens):
        record["quota"] = tokens

    async def released(_job, _backend, tokens):
        record["released"] = tokens
        w.records.append(record)

    async def live(*tokens):
        w.live.append(tokens)

    async def failed(_db, _id, **kw):
        w.failed.append(kw["error_message"])

    async def stored(_db, _id, *, content, finish_reason, chunk_count=0):
        w.stored.append((content, finish_reason))

    @asynccontextmanager
    async def a_session():
        yield AsyncMock()

    job = NS(model="m", estimated_prompt_tokens=GUESSED_PROMPT, estimated_completion_tokens=GUESSED_ANSWER)
    scheduler = MagicMock(on_job_completed=released, on_job_failed=AsyncMock())
    scheduler.create_job_from_chat_request.return_value = job
    scheduler.estimate_tokens.return_value = GUESSED_TEXT
    registry = MagicMock(report_live_success=AsyncMock(), latency_tracker=AsyncMock())
    registry.resolve_alias.side_effect = lambda m: (m, None)
    monkeypatch.setattr(inference, "get_registry", lambda: registry)
    monkeypatch.setattr(inference, "get_scheduler", lambda: scheduler)
    monkeypatch.setattr(inference, "_isolated_db_session", a_session)
    monkeypatch.setattr(inference, "_record_key_use", MagicMock())
    monkeypatch.setattr(inference.logger, "warning", lambda event, **kw: w.warnings.append((event, kw)))
    monkeypatch.setattr(session, "get_async_db_context", a_session)
    monkeypatch.setattr(redis_client, "incr_cluster_tokens", live)
    monkeypatch.setattr(dlp_worker, "enqueue_for_dlp", AsyncMock())
    for name, value in dict(
        get_config_json=AsyncMock(side_effect=lambda _db, key, default=None: default),
        create_request=AsyncMock(return_value=NS(
            id=1, request_uuid="req-1", user_id=1, api_key_id=1, is_streaming=False)),
        update_request_completed=completed, update_quota_usage=quota, update_request_failed=failed,
        create_response=stored, incr_quota_redis=AsyncMock(), mark_model_loaded=AsyncMock(),
    ).items():
        monkeypatch.setattr(crud, name, value)
    for name in ("apply_reasoning_history_policy", "apply_reasoning_policy", "apply_sampling_policy"):
        monkeypatch.setattr(inference, name, AsyncMock())

    async def route(self, *_a, **_kw):
        return NS(id=1, engine=w.engine, url="http://server-1"), None

    def answer(_request):
        body = w.answer
        return httpx.Response(200, json=body) if isinstance(body, dict) else httpx.Response(200, content=body.encode())

    async def write(self, _id, attempt, _path, isolated=False, fallback=None):
        await (fallback() if w.last_resort else attempt())

    for name, value in dict(
        _check_quota=AsyncMock(), enforce_prompt_dlp=AsyncMock(), _release_request_session=AsyncMock(),
        _response_inline_plan=AsyncMock(return_value=None), _route_request=route, _run_completion_db=write,
        _make_inference_client=lambda self, **_kw: httpx.AsyncClient(transport=httpx.MockTransport(answer)),
    ).items():
        monkeypatch.setattr(inference.InferenceService, name, value)
    for module in (v1_openai, ollama_api):
        monkeypatch.setattr(module, "get_registry", lambda: registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
    monkeypatch.setitem(app.dependency_overrides, authenticate_request, lambda: (NS(id=1), NS(id=1)))
    monkeypatch.setitem(app.dependency_overrides, get_async_db, lambda: AsyncMock())

    async def ask(path, engine, answer, stream=False, status=200):
        """What was recorded, and what the client got."""
        record.clear()
        w.engine, w.answer = engine, answer
        body = {"model": "m", "stream": stream}
        body |= {"prompt": "p"} if path == "/api/generate" else {"messages": [{"role": "user", "content": "p"}]}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            r = await client.post(path, json=body)
        assert r.status_code == status, r.text
        return dict(record), r

    w.ask = ask
    return w


def _whole(engine, counts):
    """A whole answer with these counts, in the format of the server."""
    if engine is OLLAMA:
        return {"model": "m", "message": {"role": "assistant", "content": "four"}, "done": True,
                "done_reason": "stop", **counts}
    answer = {"id": "x", "object": "chat.completion", "created": 7, "model": "m", "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "four"}, "finish_reason": "stop"}]}
    return {**answer, "usage": _usage(counts)} if counts else answer


def _usage(counts):
    prompt, answer = counts.get("prompt_eval_count"), counts.get("eval_count")
    return {"prompt_tokens": prompt, "completion_tokens": answer, "total_tokens": (prompt or 0) + (answer or 0)}


def _stream(engine, counts):
    """The same answer in pieces."""
    if engine is OLLAMA:
        return "".join(json.dumps({"model": "m", "message": {"role": "assistant", "content": text}, "done": done, **more}) + "\n"
                       for text, done, more in (("fo", False, {}), ("ur", False, {}), ("", True, {"done_reason": "stop", **counts})))
    head = {"id": "x", "object": "chat.completion.chunk", "created": 7, "model": "m"}
    events = [{**head, "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": end}]}
              for text, end in (("fo", None), ("ur", "stop"))]
    if counts:
        events.append({**head, "choices": [], "usage": _usage(counts)})
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def _answer(engine, counts, stream):
    return (_stream if stream else _whole)(engine, counts)


def _last(response):
    return json.loads(response.text.strip().split("\n")[-1])


every_way = pytest.mark.parametrize("path", PATHS)
both_engines = pytest.mark.parametrize("engine", [OLLAMA, VLLM])
whole_and_streamed = pytest.mark.parametrize("stream", [False, True])


@every_way
@both_engines
@whole_and_streamed
async def test_the_counts_of_the_server_are_recorded(world, path, engine, stream):
    """In the request's row, for the quota, for fair sharing and for the live view."""
    record, r = await world.ask(path, engine, _answer(engine, COUNTS, stream), stream)
    assert record == REAL
    assert world.live == [(12, 34, 46)]
    assert {k: _last(r)[k] for k in COUNTS} == COUNTS   # the client gets the same ones
    assert not world.warnings


@every_way
@both_engines
@whole_and_streamed
async def test_an_answer_without_counts_is_not_guessed(world, path, engine, stream):
    record, _ = await world.ask(path, engine, _answer(engine, {}, stream), stream)
    assert record == {"prompt": 0, "answer": 0, "estimated": False, "quota": 0, "released": 0}
    assert world.warnings == [("ollama_answer_without_token_counts", {"model": "m"})]


@whole_and_streamed
@pytest.mark.parametrize("counts, prompt, answer", [
    ({"prompt_eval_count": 12}, 12, 0),   # Ollama leaves out a count of 0
    ({"eval_count": 34}, 0, 34),
])
async def test_one_count_alone_is_enough(world, stream, counts, prompt, answer):
    record, _ = await world.ask("/api/chat", OLLAMA, _answer(OLLAMA, counts, stream), stream)
    assert (record["prompt"], record["answer"], record["quota"]) == (prompt, answer, prompt + answer)
    assert record["estimated"] is False and not world.warnings


@whole_and_streamed
@pytest.mark.parametrize("bad", ["12", -3, 2**31 - 1, 1e300, True, None, [5], {"n": 5}])
async def test_an_impossible_count_is_not_recorded(world, stream, bad):
    """Neither it nor the sum may be too large for the database, which would
    then refuse the whole record. 2**31 - 1 is the largest number it takes."""
    counts = {"prompt_eval_count": bad, "eval_count": 34}
    record, _ = await world.ask("/api/chat", OLLAMA, _answer(OLLAMA, counts, stream), stream)
    assert (record["prompt"], record["answer"], record["estimated"]) == (0, 34, False)


@whole_and_streamed
async def test_reasoning_and_tool_calls_are_counted(world, stream):
    """They are not in the visible text, which the estimate was made from."""
    end = {"done": True, "done_reason": "stop", "prompt_eval_count": 12, "eval_count": 5000}
    message = {"role": "assistant", "content": "", "thinking": "hm " * 9,
               "tool_calls": [{"function": {"name": "look", "arguments": {"q": 1}}}]}
    answer = {"model": "m", "message": message, **end}
    record, _ = await world.ask("/api/chat", OLLAMA, json.dumps(answer) + "\n" if stream else answer, stream)
    assert (record["answer"], record["quota"]) == (5000, 5012)


@whole_and_streamed
@pytest.mark.parametrize("reason", ["load", "unload"])
async def test_loading_a_model_costs_nothing(world, stream, reason):
    """A request without messages only loads or unloads the model. It was charged like a long
    answer. That it has no counts is normal, so there is no warning."""
    answer = {"model": "m", "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason}
    record, _ = await world.ask("/api/chat", OLLAMA, json.dumps(answer) + "\n" if stream else answer, stream)
    assert record["quota"] == 0 and not world.warnings


@every_way
async def test_what_comes_after_the_last_line_does_not_matter(world, path):
    """The answer is complete then, and the client has it."""
    answer = _stream(OLLAMA, COUNTS) + json.dumps({"error": "shutting down"}) + "\n"
    record, r = await world.ask(path, OLLAMA, answer, stream=True)
    assert record == REAL and _last(r)["done"] is True


@whole_and_streamed
async def test_an_empty_usage_field_is_like_none(world, stream):
    answer = _answer(VLLM, COUNTS, stream)
    answer = answer.replace(json.dumps(_usage(COUNTS)), "null") if stream else {**answer, "usage": None}
    record, _ = await world.ask("/api/chat", VLLM, answer, stream)
    assert record["quota"] == 0 and len(world.warnings) == 1


@pytest.mark.parametrize("tokens, cost", [(46, 46), (0, 0), (None, GUESSED_PROMPT + GUESSED_ANSWER)])
async def test_fair_sharing_takes_0_as_0(tokens, cost):
    """The real one: only an unknown count is replaced by the size of the request."""
    from backend.app.core.scheduler.fairshare import FairShareManager
    from backend.app.core.scheduler.queue import Job, JobModality

    manager = FairShareManager()
    user = await manager.register_user(1)
    job = Job(request_id="r", user_id=1, api_key_id=1, model="m", modality=JobModality.CHAT,
              estimated_prompt_tokens=GUESSED_PROMPT, estimated_completion_tokens=GUESSED_ANSWER)
    await manager.on_job_completed(job, tokens)
    assert user.recent_tokens == cost


@pytest.mark.parametrize("counts, released", [(COUNTS, 46), ({}, None)])
async def test_a_blocked_answer_gives_its_place_back_with_the_real_counts(world, monkeypatch, counts, released):
    from backend.app.services import inference
    from backend.app.services.dlp_enforcement import DlpBlockedError

    blocked = DlpBlockedError.__new__(DlpBlockedError)
    blocked.severity, blocked.categories = "high", ["test"]
    monkeypatch.setattr(inference.InferenceService, "_response_inline_plan",
                        AsyncMock(return_value=NS(block=blocked, redactions=None)))
    with pytest.raises(DlpBlockedError):
        await inference.InferenceService(AsyncMock())._complete_request(
            NS(id=1, is_streaming=False), 1, _whole(OLLAMA, counts), NS(model="m"),
            usage=inference._ollama_usage(_whole(OLLAMA, counts)))
    assert world.records == [{"released": released}] and world.failed


# -- the audit log -------------------------------------------------------------

@every_way
@both_engines
@whole_and_streamed
async def test_the_audit_log_has_the_answer(world, path, engine, stream):
    """Its text and why it ended."""
    await world.ask(path, engine, _answer(engine, COUNTS, stream), stream)
    assert world.stored == [("four", "stop")]


@pytest.mark.parametrize("setting", ["audit_log_enabled", "audit_log_responses"])
@every_way
@whole_and_streamed
async def test_the_audit_log_keeps_no_text_when_that_is_off(world, monkeypatch, path, stream, setting):
    from backend.app.settings import get_settings

    monkeypatch.setattr(get_settings(), setting, False)
    await world.ask(path, OLLAMA, _answer(OLLAMA, COUNTS, stream), stream)
    assert world.stored == [(None, "stop")]


# -- the other addresses, whose records go through the same code --------------

V1 = "/v1/chat/completions"


@both_engines
@whole_and_streamed
async def test_v1_records_the_real_counts_too(world, engine, stream):
    """They always were the real ones, but a streamed one was marked as an estimate."""
    record, _ = await world.ask(V1, engine, _answer(engine, COUNTS, stream), stream)
    assert record == REAL and world.stored == [("four", "stop")]


@both_engines
@pytest.mark.parametrize("stream, answer", [(False, GUESSED_ANSWER), (True, GUESSED_TEXT)])
async def test_v1_still_estimates_what_is_not_reported_and_says_so(world, engine, stream, answer):
    record, _ = await world.ask(V1, engine, _answer(engine, {}, stream), stream)
    assert record == {"prompt": GUESSED_PROMPT, "answer": answer, "estimated": True,
                      "quota": GUESSED_PROMPT + answer, "released": GUESSED_PROMPT + answer}


@whole_and_streamed
@pytest.mark.parametrize("path, counts, estimated", [("/api/chat", COUNTS, False), (V1, COUNTS, False), (V1, {}, True)])
async def test_the_last_resort_record_has_the_same_mark(world, path, counts, estimated, stream):
    """When the database refuses the full record, a short one is written."""
    world.last_resort = True
    record, _ = await world.ask(path, VLLM, _answer(VLLM, counts, stream), stream)
    assert record["estimated"] is estimated and "quota" not in record
    assert (record["prompt"] == 12) is not estimated
