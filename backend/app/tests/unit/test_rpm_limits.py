"""Requests-per-minute limits: the aggregate limit, and models' own.

core/rpm_limits.py is the only place a limit is resolved. The rule under test:

    every request has to fit the person's aggregate limit over all models
        (API key's own  >  person  >  group  >  MindRouter-wide default)
    and the limit of the model it asks for, if that has one,

with 0 meaning "no limit", and a refused request counted against neither. The
429 says which limit was reached and what both are.

The enforcement tests run the real ``check_rpm`` on its in-process fallback, so
the counting is real. The admin handlers run against an in-memory SQLite schema.
The source checks at the end exist because the failure they guard against is
silent: an endpoint that forgets to pass the model still works, it just ignores
the model's limit.
"""

import ast
import asyncio
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from backend.app.core import rpm_limits as rl
from backend.app.core.limit_errors import LimitExceeded, limit_exceeded_handler
from backend.app.core.rpm_limits import RpmSettings

_APP = Path(__file__).resolve().parents[2]


def _user(group_rpm=60, uid=7, has_group=True):
    return NS(id=uid, group=NS(name="staff", rpm_limit=group_rpm) if has_group else None)


def _quota(override=None):
    return NS(rpm_limit_override=override)


def _key(rpm=None):
    return NS(rpm_limit=rpm)


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key,person,group,expected", [
    # Falling through, one level at a time.
    (None, None, None, (45, "default")),
    (None, None, 60, (60, "group")),
    (None, 80, 60, (80, "user")),
    (5, 80, 60, (5, "api_key")),
    # A group or a person goes above or below the level under it.
    (None, None, 10, (10, "group")),
    (None, 20, 60, (20, "user")),
    # 0 is a setting ("no limit"), not "unset"...
    (None, None, 0, (0, "group")),
    (None, 0, 60, (0, "user")),
    # ...except on a key, where it has always meant "not set".
    (0, None, 60, (60, "group")),
])
def test_the_aggregate_limit_is_the_first_level_that_is_set(key, person, group, expected):
    # A model's limit plays no part in it.
    settings = RpmSettings(default=45, models={"m": 1})
    assert rl.aggregate_rpm(_user(group), _quota(person), settings, _key(key)) == expected


@pytest.mark.parametrize("group,model,expected", [
    (60, None, [(60, "user:7")]),
    (60, 20, [(60, "user:7"), (20, "user:7:model:big")]),
    (60, 600, [(60, "user:7"), (600, "user:7:model:big")]),  # allows no more than 60
    (0, 20, [(20, "user:7:model:big")]),
    (0, None, []),
])
def test_a_request_has_to_fit_both_limits(group, model, expected):
    settings = RpmSettings(models={} if model is None else {"Big": model})
    rules = rl.resolve_rpm(_user(group), _quota(), _key(), "big", settings)
    assert [(r.limit, r.bucket) for r in rules] == expected


def test_a_key_with_its_own_limit_still_has_to_fit_the_models():
    rules = rl.resolve_rpm(_user(), _quota(), _key(500), "big", RpmSettings(models={"big": 20}))
    assert [(r.limit, r.source) for r in rules] == [(500, "api_key"), (20, "model")]


def test_a_missing_quota_row_group_or_key_still_gets_a_limit():
    settings = RpmSettings(default=45)
    assert rl.aggregate_rpm(_user(60), None, settings) == (60, "group")
    assert rl.aggregate_rpm(_user(has_group=False), None, settings, None) == (45, "default")


def test_model_names_match_without_regard_to_case():
    settings = RpmSettings(models={"Qwen/Qwen3-Embedding-8B": 600})
    assert settings.for_model("qwen/qwen3-embedding-8b") == 600
    assert settings.for_model("qwen/qwen3") is None
    assert settings.for_model(None) is None


# --------------------------------------------------------------------------
# Enforcement: real counting, on check_rpm's in-process fallback
# --------------------------------------------------------------------------


@pytest.fixture
def limits(monkeypatch):
    """Set the limits; aliases resolve through a stub registry."""
    from backend.app.core import redis_client
    from backend.app.core.telemetry import registry
    from backend.app.security.rate_limits import reset_local_limiter

    monkeypatch.setattr(redis_client, "_available", False)
    monkeypatch.setattr(redis_client, "get_settings", lambda: NS(rate_limit_local_fallback=True))
    aliases = {"best": "big"}
    monkeypatch.setattr(registry, "get_registry",
                        lambda: NS(resolve_alias=lambda m: (aliases.get(m, m), m if m in aliases else None)))
    reset_local_limiter()

    def configure(**kw):
        monkeypatch.setattr(rl, "get_rpm_settings", AsyncMock(return_value=RpmSettings(**kw)))

    configure()
    yield configure
    reset_local_limiter()


async def _allowed(n, user, model, key=None, quota=None):
    """How many of n requests in a row get through."""
    ok = 0
    for _ in range(n):
        try:
            await rl.enforce_rpm(user, quota, key, model)
            ok += 1
        except HTTPException as e:
            assert e.status_code == 429
    return ok


async def _refusal(user, model, key=None, quota=None):
    with pytest.raises(LimitExceeded) as exc:
        await rl.enforce_rpm(user, quota, key, model)
    return exc.value


async def test_all_models_count_toward_the_aggregate_limit(limits):
    limits(models={"big": 2})
    user = _user(group_rpm=6)
    assert await _allowed(2, user, "big") == 2
    assert await _allowed(1, user, "a") + await _allowed(1, user, None) == 2
    assert await _allowed(9, user, "b") == 2
    assert await _allowed(1, user, "big") == 0


async def test_being_refused_by_a_model_does_not_use_up_the_aggregate_limit(limits):
    """The point of naming the model: the caller can move on to another one."""
    limits(models={"big": 2})
    user = _user(group_rpm=6)
    assert await _allowed(50, user, "big") == 2
    assert await _allowed(50, user, "other") == 4


async def test_being_over_the_aggregate_limit_does_not_use_up_a_models(limits):
    limits(models={"big": 2})
    assert await _allowed(9, _user(group_rpm=1), "big") == 1
    assert await _allowed(9, _user(group_rpm=60), "big") == 1  # same person, raised meanwhile


async def test_a_model_limit_above_the_aggregate_limit_changes_nothing(limits):
    limits(models={"small": 600})
    assert await _allowed(20, _user(group_rpm=5), "small") == 5


async def test_a_model_limit_applies_to_people_without_an_aggregate_one(limits):
    limits(models={"big": 3})
    assert await _allowed(20, _user(group_rpm=0), "big") == 3
    assert await _allowed(200, _user(group_rpm=0), "other") == 200


async def test_each_person_is_counted_separately(limits):
    limits(models={"big": 2})
    assert await _allowed(5, _user(uid=1), "big") == 2
    assert await _allowed(5, _user(uid=2), "big") == 2


async def test_other_spellings_share_the_models_count(limits):
    limits(models={"big": 2})
    user = _user()
    assert await _allowed(1, user, "big") + await _allowed(1, user, "BIG") == 2
    assert await _allowed(4, user, "Big") == 0


async def test_enforcement_does_not_resolve_a_name_twice(limits):
    """Callers pass the real name. "best" is an alias here, but a loaded model
    may have that name too, and then its requests are its own."""
    limits(models={"big": 1})
    assert rl.real_model_name("best") == "big"
    assert await _allowed(5, _user(group_rpm=5), "best") == 5


async def test_the_429_for_a_models_limit(limits):
    limits(models={"Big": 2})
    user = _user(group_rpm=10)
    assert await _allowed(1, user, "other") + await _allowed(2, user, "Big") == 3
    e = await _refusal(user, "Big")
    wait = e.rate_limit["retry_after_seconds"]
    assert 1 <= wait <= 60 and e.headers == {"Retry-After": str(wait)}
    assert e.detail == (
        "Rate limit exceeded: 2 requests per minute (current: 2). "
        f"This limit applies to the model 'Big'. Try again in {wait} seconds."
    )
    assert e.rate_limit == {
        "exceeded": "model",
        "model": "Big",
        "retry_after_seconds": wait,
        "limits": {
            "aggregate": {"requests_per_minute": 10, "current": 3, "resets_in_seconds": wait,
                          "source": "group", "group": "staff"},
            "model": {"model": "Big", "requests_per_minute": 2, "current": 2, "resets_in_seconds": wait},
        },
    }


@pytest.mark.parametrize("key,person,group,source,words", [
    (3, 5, 9, "api_key", "set on your API key"),
    (None, 3, 9, "user", "set for your account"),
    (None, None, 3, "group", "set by your group"),
    (None, None, None, "default", "the MindRouter default"),
])
async def test_the_429_for_the_aggregate_limit(limits, key, person, group, source, words):
    limits(default=3)
    user, quota = _user(group), _quota(person)
    assert await _allowed(3, user, "a", _key(key), quota) == 3
    e = await _refusal(user, "b", _key(key), quota)
    wait = e.rate_limit["retry_after_seconds"]
    assert e.detail == (
        "Rate limit exceeded: 3 requests per minute (current: 3). This is your aggregate limit, "
        f"which covers all models together ({words}). Try again in {wait} seconds."
    )
    aggregate = {"requests_per_minute": 3, "current": 3, "resets_in_seconds": wait, "source": source}
    if source == "group":
        aggregate["group"] = "staff"
    assert e.rate_limit == {
        "exceeded": "aggregate", "model": None, "retry_after_seconds": wait,
        "limits": {"aggregate": aggregate, "model": None},
    }


async def test_with_both_limits_full_the_429_names_the_aggregate_one(limits):
    """Backing off only the model would not help."""
    limits(models={"big": 2})
    user = _user(group_rpm=2)
    assert await _allowed(2, user, "big") == 2
    e = await _refusal(user, "big")
    assert (e.rate_limit["exceeded"], e.rate_limit["model"]) == ("aggregate", None)
    assert e.rate_limit["limits"]["model"]["current"] == 2
    assert "(set by your group). The limit for the model 'big' is reached too. Try again in" in e.detail


async def test_the_429_waits_for_every_full_limit(limits, monkeypatch):
    """Two windows can end at different times; the request needs both open."""
    from backend.app.core import redis_client

    limits(models={"big": 2})
    monkeypatch.setattr(redis_client, "check_rpm", AsyncMock(return_value=(False, [(60, 5), (2, 41)])))
    refused = (await _refusal(_user(60), "big")).rate_limit
    assert refused["retry_after_seconds"] == 41
    # Each limit's own wait, so a client can go on with other models after 5 s.
    assert [refused["limits"][k]["resets_in_seconds"] for k in ("aggregate", "model")] == [5, 41]
    # A limit that is not full does not hold the request up.
    monkeypatch.setattr(redis_client, "check_rpm", AsyncMock(return_value=(False, [(60, 5), (1, 41)])))
    assert (await _refusal(_user(60), "big")).rate_limit["retry_after_seconds"] == 5


async def test_clients_can_still_read_the_number_from_the_sentence(limits):
    """VandalChat does, when /v1/me/limits is not available. "quota" would turn
    it into insufficient_quota on /v1/responses, which clients do not retry."""
    limits(models={"big": 1})
    user = _user(group_rpm=2)
    await rl.enforce_rpm(user, None, None, "big")
    of_model = (await _refusal(user, "big")).detail
    await rl.enforce_rpm(user, None, None, "a")
    of_person = (await _refusal(user, "a")).detail
    for detail, number in ((of_model, "1"), (of_person, "2")):
        assert re.match(r"Rate limit exceeded: (\d+) requests per minute \(current: \d+\)", detail).group(1) == number
        assert "quota" not in detail.lower()


async def test_moving_to_another_model_checks_only_that_models_limit(limits):
    """The decisions fallback: the request was counted on its way in."""
    limits(models={"spare": 1})
    user = _user(group_rpm=1)
    await rl.enforce_rpm(user, None, None, "first")
    await rl.enforce_model_rpm(user, "unlimited")
    await rl.enforce_model_rpm(user, "spare")
    with pytest.raises(LimitExceeded) as exc:
        await rl.enforce_model_rpm(user, "spare")
    assert exc.value.rate_limit["exceeded"] == "model"
    assert exc.value.rate_limit["limits"]["aggregate"] is None


def test_the_429_for_a_used_up_token_budget():
    from datetime import datetime, timedelta, timezone

    from backend.app.core.quota_budget import token_quota_exceeded

    start = datetime.now(timezone.utc) - timedelta(days=28)
    for stored in (start, start.replace(tzinfo=None)):  # MariaDB drops the zone
        e = token_quota_exceeded(
            NS(budget_period_start=stored, budget_period_days=30, tokens_used=120), 100)
        assert (e.status_code, e.detail, e.headers) == (429, "Token quota exceeded", None)
        assert 2 * 86400 - 60 < e.rate_limit.pop("retry_after_seconds") <= 2 * 86400
        assert e.rate_limit == {
            "exceeded": "token_budget", "model": None,
            "limits": {"token_budget": {
                "tokens": 100, "used": 120, "resets_at": (start + timedelta(days=30)).isoformat()}},
        }
    # Without a quota row there is no period, only the group's budget.
    e = token_quota_exceeded(None, 100, detail="Too big", needed=500)
    assert (e.detail, e.rate_limit["retry_after_seconds"]) == ("Too big", None)
    assert e.rate_limit["limits"]["token_budget"] == {"tokens": 100, "used": 0, "resets_at": None, "needed": 500}
    # A job larger than the whole budget will not fit in the next period either.
    row = NS(budget_period_start=start, budget_period_days=30, tokens_used=20)
    assert token_quota_exceeded(row, 100, needed=90).rate_limit["retry_after_seconds"] > 0
    assert token_quota_exceeded(row, 100, needed=500).rate_limit["retry_after_seconds"] is None
    # Reset is due: the next request does it, so never report a wait of 0 or less.
    old = NS(budget_period_start=start - timedelta(days=90), budget_period_days=30, tokens_used=1)
    assert token_quota_exceeded(old, 1).rate_limit["retry_after_seconds"] == 1


# --------------------------------------------------------------------------
# The chat endpoints, over HTTP
# --------------------------------------------------------------------------


@pytest.fixture
def client(limits, monkeypatch):
    """The real routers and quota check; only the model's answer is faked."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend.app.api import anthropic_api, ollama_api, responses_api, v1_openai
    from backend.app.api.auth import authenticate_request
    from backend.app.core.telemetry import registry
    from backend.app.db.session import get_async_db
    from backend.app.services import inference

    limits(models={"big": 1})
    service = inference.InferenceService
    monkeypatch.setattr(service, "__init__", lambda self, db: setattr(self, "db", db))
    monkeypatch.setattr(service, "enforce_prompt_dlp", AsyncMock())
    monkeypatch.setattr(inference.crud, "reset_quota_if_needed", AsyncMock())
    monkeypatch.setattr(inference.crud, "get_user_quota", AsyncMock(return_value=None))

    async def answer(self, request, user, api_key, http_request, *args, skip_quota_check=False, **kw):
        assert skip_quota_check, "the request would be counted twice"
        yield b"data: [DONE]\n\n"

    monkeypatch.setattr(service, "stream_chat_completion", answer)
    monkeypatch.setattr(service, "stream_ollama_chat", answer)
    app = FastAPI()
    app.add_exception_handler(LimitExceeded, limit_exceeded_handler)
    monkeypatch.setattr(v1_openai.crud, "get_config_json",
                        AsyncMock(side_effect=lambda db, key, default=None: default))
    monkeypatch.setattr("backend.app.services.feature_access.image_generation_allowed", AsyncMock(return_value=True))
    for module in (v1_openai, anthropic_api, ollama_api, responses_api):
        monkeypatch.setattr(module, "get_registry", registry.get_registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
        app.include_router(module.router)
    app.dependency_overrides[authenticate_request] = lambda: (_user(), NS(id=1, rpm_limit=None))
    app.dependency_overrides[get_async_db] = lambda: NS(commit=AsyncMock())
    return TestClient(app)


_MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"messages": _MESSAGES}),
    ("/v1/completions", {"prompt": "hi"}),
    ("/anthropic/v1/messages", {"messages": _MESSAGES, "max_tokens": 5}),
    ("/api/chat", {"messages": _MESSAGES}),
    ("/api/generate", {"prompt": "hi"}),
])
def test_a_streamed_request_over_the_limit_gets_a_429(client, path, body):
    """The check used to run inside the stream, after "200 OK" had gone out:
    the client got an empty answer and no reason."""
    first = client.post(path, json={"model": "best", "stream": True, **body})  # an alias of "big"
    assert first.status_code == 200
    second = client.post(path, json={"model": "big", "stream": True, **body})
    assert second.status_code == 429
    body = second.json()
    assert body["detail"].startswith("Rate limit exceeded: 1 requests per minute (current: 1). ")
    assert (body["rate_limit"]["exceeded"], body["rate_limit"]["model"]) == ("model", "big")
    assert body["rate_limit"]["limits"]["aggregate"]["current"] == 1
    assert second.headers["Retry-After"] == str(body["rate_limit"]["retry_after_seconds"])


# The other JSON endpoints that take a model, asked by an alias of "big".
_BY_MODEL = [
    ("/v1/responses", {"input": "hi"}),
    ("/v1/responses", {"input": "hi", "stream": True}),
    ("/v1/responses/input_tokens", {"input": "hi"}),
    ("/v1/embeddings", {"input": "hi"}),
    ("/api/embeddings", {"prompt": "hi"}),
    ("/v1/rerank", {"query": "a", "documents": ["b"]}),
    ("/v1/score", {"text_1": "a", "text_2": "b"}),
    ("/v1/images/generations", {"prompt": "a hedgehog"}),
    ("/v1/tokenize", {"prompt": "hi"}),
]


@pytest.mark.parametrize("path,body", _BY_MODEL, ids=lambda v: v if isinstance(v, str) else "-".join(v))
def test_the_other_endpoints_apply_the_models_limit_under_its_real_name(client, monkeypatch, path, body):
    """An endpoint that passes no model, or the alias, still works and just
    ignores the limit."""
    asyncio.run(rl.enforce_rpm(_user(), None, None, "big"))  # its one request this minute
    r = client.post(path, json={"model": "best", **body})
    assert r.status_code == 429, r.text
    assert r.json()["rate_limit"]["model"] == "big"


@pytest.mark.parametrize("path,model,request_", [
    ("/v1/systemone", "clef", {"json": {"state": "s", "questions": {"q": {"type": "noul", "instructions": "Yes?"}}}}),
    ("/v1/systemone/extract", "clairic", {"json": {"state": "s", "fields": {"vendor": {"type": "text"}}}}),
    ("/v1/audio/speech", "kokoro", {"json": {"input": "hi"}}),
    ("/v1/audio/transcriptions", "whisper-large-v3-turbo",
     {"files": {"file": ("a.wav", b"x", "audio/wav")}, "data": {"model": "whisper-1"}}),
], ids=lambda v: v if isinstance(v, str) else "")
def test_decision_extraction_and_speech_models_have_limits_too(client, limits, monkeypatch, path, model, request_):
    """Asked without a model or by a stand-in name, as most callers do."""
    from backend.app.api import decisions_api, extract_api, voice_api
    from backend.app.services import decisions, extract

    for api in (decisions_api, extract_api, voice_api):
        client.app.include_router(api.router)
    servers = {"url": "https://m:8001", "api_key": "k"}
    monkeypatch.setattr(decisions, "_load_settings", AsyncMock(return_value={
        "decisions.enabled": True, "decisions.default_model": "clef", "decisions.upstreams": {"clef": servers}}))
    monkeypatch.setattr(extract, "_load_settings", AsyncMock(return_value={
        "extract.enabled": True, "extract.upstreams": {"clairic": servers}}))
    limits(models={model: 1, "big": 1})
    asyncio.run(rl.enforce_rpm(_user(), None, None, "big"))  # another model's count is its own
    asyncio.run(rl.enforce_rpm(_user(), None, None, model))
    r = client.post(path, **request_)
    assert r.status_code == 429, r.text
    assert (r.json()["rate_limit"]["exceeded"], r.json()["rate_limit"]["model"]) == ("model", model)
    assert r.json()["rate_limit"]["limits"]["aggregate"]["current"] == 2


@pytest.mark.parametrize("form", [{}, {"model": "best"}], ids=["default model", "named"])
@pytest.mark.parametrize("path", ["/v1/ocr", "/v1/ocrmd"])
def test_a_document_counts_once_for_the_model_that_reads_it(client, monkeypatch, path, form):
    """The OCR default is usually an alias; its model's limit has to apply."""
    from backend.app.api import v1_openai

    read = AsyncMock(return_value={"content": "text", "format": "markdown", "pages": 9, "chunks_processed": 9,
                                   "usage": {}})
    monkeypatch.setattr("backend.app.services.ocr.perform_ocr", read)
    monkeypatch.setattr(v1_openai.crud, "get_config_json", AsyncMock(
        side_effect=lambda db, key, default=None: "best" if key == "ocr.default_model" else default))
    send = lambda: client.post(path, files={"file": ("a.png", b"x", "image/png")}, data=form)  # noqa: E731
    assert send().status_code == 200
    assert read.await_args.kwargs["model"] == "big"
    refused = send()
    assert refused.status_code == 429 and refused.headers["Retry-After"]
    assert "This limit applies to the model 'big'." in refused.text
    assert read.await_count == 1
    if path == "/v1/ocr":
        assert refused.json()["rate_limit"]["limits"]["aggregate"]["current"] == 1  # nine pages, one request


@pytest.mark.parametrize("name", [["big"], {"a": 1}, 7], ids=str)
def test_an_image_model_that_is_not_text_is_the_callers_mistake(client, name):
    assert client.post("/v1/images/generations", json={"model": name, "prompt": "x"}).status_code == 400


def test_an_image_alias_may_point_to_a_model_with_an_unusual_name(client, monkeypatch):
    """The name check is for what the caller sends, not for what a server reports."""
    from backend.app.api import v1_openai

    asked = []

    async def image(self, canonical, *args, **kw):
        asked.append(canonical.model)
        return {"data": []}

    monkeypatch.setattr(v1_openai.InferenceService, "image_generation", image)
    monkeypatch.setattr(v1_openai, "get_registry", lambda: NS(
        resolve_alias=lambda name: ("odd name (v2)", name) if name == "odd" else (name, None)))
    assert client.post("/v1/images/generations", json={"model": "odd", "prompt": "x"}).status_code == 200
    assert asked == ["odd name (v2)"]


def test_an_image_request_is_counted_before_the_prompt_judge(client, monkeypatch):
    """The judge is a model call too. Before, a client over its limit, or one
    sending refused prompts in a loop, could keep the judges busy for free."""
    from backend.app.api import v1_openai

    judged = []

    async def judge(**kw):
        judged.append(kw["prompt"])
        return NS(passed=kw["prompt"] == "good", reason="no", is_unclear=False, to_dict=dict)

    async def image(self, *args, skip_quota_check=False):
        assert skip_quota_check, "the request would be counted twice"
        return {"data": []}

    monkeypatch.setattr("backend.app.services.image_policy.evaluate_prompt", judge)
    monkeypatch.setattr(v1_openai.crud, "get_config_json",
                        AsyncMock(side_effect=lambda db, key, default=None: "a policy" if key == "img.policy" else default))
    monkeypatch.setattr(v1_openai.crud, "create_request", AsyncMock(return_value=NS()))
    monkeypatch.setattr(v1_openai.InferenceService, "image_generation", image)
    send = lambda **kw: client.post("/v1/images/generations", json={"model": "best", "prompt": "x", **kw})  # noqa: E731
    assert send(model="other", prompt="good").status_code == 200
    assert send(size="1x9999999").status_code == 400  # not a valid request: neither judged nor counted
    assert send().status_code == 400  # refused by the judge, and counted
    assert send().status_code == 429
    assert judged == ["good", "x"]


async def test_the_chat_page_checks_before_it_pays_for_a_web_search(limits, monkeypatch):
    from backend.app.dashboard import chat

    limits(models={"big": 1})
    search, model_call = AsyncMock(return_value=[]), AsyncMock(return_value={"choices": []})
    user, key, db = _user(), NS(id=1, rpm_limit=None), NS(commit=AsyncMock(), flush=AsyncMock())
    monkeypatch.setattr(chat, "_get_chat_user", AsyncMock(return_value=(user, key)))
    monkeypatch.setattr(chat, "brave_web_search", search)
    monkeypatch.setattr(chat, "get_registry", lambda: NS(get_healthy_backends=AsyncMock(return_value=[])))
    monkeypatch.setattr(chat, "get_client_ip", lambda request: None)
    monkeypatch.setattr(chat.crud, "get_config_json", AsyncMock(side_effect=lambda db, key, default=None: default))
    monkeypatch.setattr(chat.crud, "reset_quota_if_needed", AsyncMock())
    monkeypatch.setattr(chat.crud, "get_user_quota", AsyncMock(return_value=None))
    conversation = NS(id=5, user_id=user.id, title="t")
    monkeypatch.setattr(chat, "chat_crud", NS(
        get_conversation=AsyncMock(return_value=conversation), create_message=AsyncMock(return_value=NS(id=1)),
        get_conversation_messages=AsyncMock(return_value=[NS(role="user", content="hi", attachments=[])])))
    monkeypatch.setattr(chat.InferenceService, "__init__", lambda self, db: setattr(self, "db", db))
    monkeypatch.setattr(chat.InferenceService, "chat_completion", model_call)
    body = {"conversation_id": 5, "content": "hi", "model": "big", "stream": False, "web_search": True}
    request = NS(json=AsyncMock(return_value=body))
    assert (await chat.chat_completions(request, db)).status_code == 200
    assert model_call.await_args.kwargs == {"skip_quota_check": True}  # counted once
    refused = await chat.chat_completions(request, db)
    assert refused.status_code == 429 and "the model 'big'" in json.loads(refused.body)["error"]
    assert (search.await_count, model_call.await_count) == (1, 1)


@pytest.mark.parametrize("module,check,args", [
    ("backend.app.api.voice_api", "_check_quota", ()),
    ("backend.app.api.search_api", "_check_search_quota", ({},)),
])
async def test_voice_and_search_say_so_when_the_token_budget_is_used_up(monkeypatch, module, check, args):
    from datetime import datetime

    module = importlib.import_module(module)
    quota = NS(token_budget_override=10, tokens_used=10, budget_period_start=datetime(2026, 1, 1), budget_period_days=30)
    monkeypatch.setattr(module.crud, "reset_quota_if_needed", AsyncMock())
    monkeypatch.setattr(module.crud, "get_user_quota", AsyncMock(return_value=quota))
    with pytest.raises(LimitExceeded) as exc:
        await getattr(module, check)(None, _user(), *args)
    assert exc.value.rate_limit["exceeded"] == "token_budget"


def test_the_app_registers_the_429_handler(monkeypatch):
    """Without it FastAPI answers with the sentence alone, and nothing fails."""
    from backend.app.settings import get_settings

    monkeypatch.setenv("SECRET_KEY", "x" * 40)  # the app refuses to start without one
    get_settings.cache_clear()
    try:
        from backend.app.main import create_app

        assert create_app().exception_handlers[LimitExceeded] is limit_exceeded_handler
    finally:
        get_settings.cache_clear()


def test_the_responses_api_puts_the_limits_next_to_its_error_object():
    from backend.app.api.responses_api import _reshape_http_exception

    limit = {"exceeded": "model", "model": "big"}
    r = _reshape_http_exception(LimitExceeded("Rate limit exceeded: 1 requests per minute", limit, 9))
    body = json.loads(r.body)
    assert (r.status_code, body["error"]["code"], body["rate_limit"]) == (429, "rate_limit_exceeded", limit)
    assert r.headers["Retry-After"] == "9"
    body = json.loads(_reshape_http_exception(LimitExceeded("Token quota exceeded", {"exceeded": "token_budget"})).body)
    assert (body["error"]["code"], body["rate_limit"]["exceeded"]) == ("insufficient_quota", "token_budget")
    # A 429 about something else (too many jobs) has no such object.
    assert "rate_limit" not in json.loads(_reshape_http_exception(HTTPException(429, "busy")).body)


# --------------------------------------------------------------------------
# Stored settings
# --------------------------------------------------------------------------


def test_nothing_stored_means_the_built_in_default():
    assert rl.parse_settings(None, None) == RpmSettings(default=60, models={})


def test_one_bad_entry_does_not_disable_the_others():
    s = rl.parse_settings("abc", {"a": 5, "b": -1, "c": "9", "d": True, "e": None, "": 3, "f": 0, "g": 10**9})
    assert s == RpmSettings(default=60, models={"a": 5})  # 0 = no limit of its own
    assert rl.parse_settings(0, ["not", "a", "dict"]) == RpmSettings(default=0)
    assert rl.parse_settings(True, None).default == 60


@pytest.mark.parametrize("raw,expected", [
    ("", None), ("   ", None), (None, None), ("0", 0), ("60", 60), (" 1,000 ", 1000),
])
def test_form_field(raw, expected):
    assert rl.parse_rpm_field(raw) == expected


@pytest.mark.parametrize("raw", ["-5", "1.5", "abc", "1e3", "10000001", "²", "٣"])
def test_form_field_refuses_anything_else(raw):
    with pytest.raises(ValueError, match="RPM limit"):
        rl.parse_rpm_field(raw)


def test_the_default_cannot_be_blank():
    with pytest.raises(ValueError, match="required"):
        rl.parse_rpm_field("", blank_ok=False)


@pytest.fixture
def unread(monkeypatch):
    """A worker that has not read the settings yet. The lock belongs to one
    event loop, and each test has its own."""
    monkeypatch.setattr(rl, "_settings_cache", None)
    monkeypatch.setattr(rl, "_settings_changed_at", float("-inf"))
    monkeypatch.setattr(rl, "_settings_lock", asyncio.Lock())


async def test_settings_are_cached_and_survive_a_database_outage(unread, monkeypatch):
    """A database hiccup must not lift a large model's limit."""
    from backend.app.db import session

    state = NS(settings=RpmSettings(models={"big": 2}), reads=0, broken=False, now=1000.0)

    class _Ctx:
        async def __aenter__(self):
            if state.broken:
                raise RuntimeError("database gone")

        async def __aexit__(self, *a):
            return False

    async def load(db):
        state.reads += 1
        await asyncio.sleep(0)  # as a real read does: other requests run meanwhile
        return state.settings

    monkeypatch.setattr(session, "get_async_db_context", _Ctx)
    monkeypatch.setattr(rl, "load_rpm_settings", load)
    monkeypatch.setattr(rl.time, "monotonic", lambda: state.now)
    try:
        state.broken = True
        assert await rl.get_rpm_settings() == RpmSettings()  # never read: built-in default
        state.broken = False
        assert (await rl.get_rpm_settings()).models == {"big": 2}  # and tried again at once
        state.settings = RpmSettings(models={"big": 3})
        assert (await rl.get_rpm_settings()).models == {"big": 2} and state.reads == 1  # cached
        state.broken = True
        state.now += 31
        assert (await rl.get_rpm_settings()).models == {"big": 2}  # last known
        state.broken = False
        state.now += 31
        assert (await rl.get_rpm_settings()).models == {"big": 3}
        rl.reset_rpm_settings_cache()
        state.broken = True
        assert (await rl.get_rpm_settings()).models == {"big": 3}  # not lifted right after a save either
        state.broken = False
        state.settings = RpmSettings()
        rl.reset_rpm_settings_cache()
        assert (await rl.get_rpm_settings()).models == {}  # an admin change applies at once here
        # A burst on a worker that was idle for hours: one request reads, and
        # none of the others gets the old limits meanwhile.
        state.reads, state.now, state.settings = 0, state.now + 9999, RpmSettings(models={"big": 4})
        burst = await asyncio.gather(*[rl.get_rpm_settings() for _ in range(40)])
        assert state.reads == 1
        assert [s.models for s in burst] == [{"big": 4}] * 40
        state.now += 31

        async def cancelled(db):
            raise asyncio.CancelledError

        monkeypatch.setattr(rl, "load_rpm_settings", cancelled)
        with pytest.raises(asyncio.CancelledError):
            await rl.get_rpm_settings()
        monkeypatch.setattr(rl, "load_rpm_settings", load)
        await rl.get_rpm_settings()
        assert state.reads == 2  # a client that left does not hold up a change
    finally:
        rl.reset_rpm_settings_cache()


async def test_waiting_for_the_settings_cannot_block_the_database_pool(unread, monkeypatch):
    """Each waiting request holds a connection and the reader needs one more:
    with all of them taken, the wait has to end by itself."""
    from backend.app.db import session

    pool = asyncio.Semaphore(5)

    class _Ctx:
        async def __aenter__(self):
            await pool.acquire()

        async def __aexit__(self, *a):
            pool.release()

    async def request():
        async with _Ctx():
            await asyncio.sleep(0)  # until all of them hold a connection
            return await rl.get_rpm_settings()

    monkeypatch.setattr(session, "get_async_db_context", _Ctx)
    monkeypatch.setattr(rl, "load_rpm_settings", AsyncMock(return_value=RpmSettings(models={"big": 3})))
    monkeypatch.setattr(rl, "_settings_cache", (RpmSettings(models={"big": 2}), float("-inf")))
    monkeypatch.setattr(rl, "_SETTINGS_WAIT_S", 0.05)
    results = await asyncio.wait_for(asyncio.gather(*[request() for _ in range(5)]), 5)
    assert [r.models["big"] for r in results] == [3, 2, 2, 2, 2]  # the last known, not no limit
    assert (await rl.get_rpm_settings()).models == {"big": 3}


async def test_a_limit_saved_while_the_old_one_is_being_read_applies_at_once(unread, monkeypatch):
    from contextlib import nullcontext

    from backend.app.db import session

    read, go_on = asyncio.Event(), asyncio.Event()
    state = NS(limit=100)

    async def load(db):
        settings = RpmSettings(models={"big": state.limit})
        read.set()
        await go_on.wait()
        return settings

    monkeypatch.setattr(session, "get_async_db_context", nullcontext)
    monkeypatch.setattr(rl, "load_rpm_settings", load)
    before = asyncio.create_task(rl.get_rpm_settings())
    await read.wait()
    state.limit = 2
    rl.reset_rpm_settings_cache()  # what the admin page does after saving
    after = asyncio.create_task(rl.get_rpm_settings())
    await asyncio.sleep(0)
    go_on.set()
    await before
    assert (await after).models == {"big": 2}


# --------------------------------------------------------------------------
# Admin pages, on a real (SQLite) schema
# --------------------------------------------------------------------------


@pytest.fixture
async def db():
    pytest.importorskip("aiosqlite")
    from sqlalchemy import BigInteger, Integer, MetaData
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.db.models import Base

    # SQLite numbers only INTEGER keys by itself; see test_bootstrap_cli.py.
    copy = MetaData()
    for name in ("groups", "users", "quotas", "app_config", "admin_audit_log", "nodes", "backends", "models",
                 "model_aliases"):
        for column in Base.metadata.tables[name].to_metadata(copy).primary_key.columns:
            if isinstance(column.type, BigInteger):
                column.type = Integer()

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(copy.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


@pytest.fixture
async def world(db, monkeypatch):
    """An admin (signed in), two groups, a member, and one model."""
    from backend.app.dashboard import routes
    from backend.app.db.models import Backend, BackendEngine, Group, Model, Quota, User

    admins = Group(name="admin", display_name="Admin", token_budget=0, rpm_limit=1000, is_admin=True)
    staff = Group(name="staff", display_name="Staff", token_budget=0, rpm_limit=120)
    db.add_all([admins, staff])
    await db.flush()
    admin = User(username="root", email="root@example.edu", group_id=admins.id)
    member = User(username="alice", email="alice@example.edu", group_id=staff.id)
    db.add_all([admin, member])
    await db.flush()
    backend = Backend(name="b1", url="http://b1:8000", engine=BackendEngine.VLLM)
    db.add_all([Quota(user_id=admin.id), Quota(user_id=member.id), backend])
    await db.flush()
    db.add(Model(backend_id=backend.id, name="Org/Big-Model"))
    await db.commit()

    who = NS(id=admin.id)
    monkeypatch.setattr(routes, "get_session_user_id", lambda request: who.id)
    monkeypatch.setattr(routes, "get_client_ip", lambda request: "127.0.0.1")
    return NS(routes=routes, db=db, admin=admin, member=member, admins=admins, staff=staff, who=who)


async def _audit(db):
    from sqlalchemy import select

    from backend.app.db.models import AdminAuditLog

    return (await db.execute(select(AdminAuditLog).order_by(AdminAuditLog.id.desc()).limit(1))).scalar_one_or_none()


async def _limit_for(w, user, model=None):
    from backend.app.db import crud

    user = await crud.get_user_by_id(w.db, user.id)
    await w.db.refresh(user, ["group"])  # each request has its own session
    quota = await crud.get_user_quota(w.db, user.id)
    rules = rl.resolve_rpm(user, quota, None, model, await rl.load_rpm_settings(w.db))
    return min(rule.limit for rule in rules)


async def test_setting_changing_and_removing_a_model_limit(world):
    async def save(value, name="Org/Big-Model"):
        r = await world.routes.set_model_rpm_limit(NS(), model_name=name, rpm_limit=value, db=world.db)
        return r.headers["location"]

    assert await save("20") == "/admin/models?success=rpm_limit_set"
    assert await _limit_for(world, world.member, "org/big-model") == 20
    assert await _limit_for(world, world.admin, "org/big-model") == 20
    audit = await _audit(world.db)
    assert (audit.action, audit.entity_id) == ("model.set_rpm_limit", "Org/Big-Model")
    assert (audit.before_value, audit.after_value) == ({"rpm_limit": None}, {"rpm_limit": 20})

    assert await save("500") == "/admin/models?success=rpm_limit_set"
    assert (await _audit(world.db)).before_value == {"rpm_limit": 20}
    assert await _limit_for(world, world.member, "Org/Big-Model") == 120  # still in the aggregate limit
    assert await _limit_for(world, world.admin, "Org/Big-Model") == 500

    assert await save("0") == "/admin/models?success=rpm_limit_removed"
    assert (await rl.load_rpm_settings(world.db)).models == {}
    await save("20")
    assert await save("") == "/admin/models?success=rpm_limit_removed"
    assert await _limit_for(world, world.member, "Org/Big-Model") == 120

    assert "error=RPM+limit+must+be" in await save("fast")
    assert "Model+not+found" in await save("5", name="nope")


async def _models_page(w, monkeypatch):
    """The page as an admin sees it, by model name: its row and its details."""
    from starlette.requests import Request

    monkeypatch.setattr(w.routes, "_admin_masquerade_context", AsyncMock(return_value={"is_read_only": False}))
    request = Request({"type": "http", "method": "GET", "path": "/admin/models", "query_string": b"", "headers": [],
                       "server": ("test", 80), "scheme": "http", "session": {}})
    page = (await w.routes.admin_models(request, success=None, error=None, db=w.db)).body.decode()
    rows = page.split('<tr class="model-row"')[1:]
    return page, {re.search(r'<code class="fw-semibold">(.*?)</code>', row).group(1): row for row in rows}


async def test_configured_models_are_on_the_models_page_like_the_others(world, monkeypatch):
    """Decision and extraction servers report no models, and a speech server
    set by URL is never asked. Their models are named in the settings."""
    from backend.app.db import crud
    from backend.app.db.models import Backend, BackendEngine, BackendStatus

    w = world
    page, rows = await _models_page(w, monkeypatch)
    assert list(rows) == ["Org/Big-Model"] and "Edit Metadata" in page  # none are configured yet

    w.db.add(Backend(name="clef-1", url="https://D:8001", engine=BackendEngine.DECISION, status=BackendStatus.HEALTHY))
    for key, value in {
        "decisions.upstreams": {"clef": {"url": "https://d:8001/", "api_key": "secret-1",
                                         "replicas": [{"url": "https://d2:8001", "api_key": "secret-2"}]}},
        "extract.upstreams": {"clairic": {"url": "https://e:8001", "api_key": "secret-3"}},
        "voice.tts_url": "http://t:8880", "voice.tts_api_key": "secret-4",
        "voice.stt_url": "http://s:8000", "voice.stt_model": "whisper-x",
    }.items():
        await crud.set_config(w.db, key, value)
    await w.db.commit()

    page, rows = await _models_page(w, monkeypatch)
    assert list(rows) == ["clairic", "clef", "kokoro", "Org/Big-Model", "tts-1", "tts-1-hd", "whisper-x"]
    assert "secret-" not in page
    assert "7 unique models" in page
    assert "clef-1" in rows["clef"] and "Healthy" in rows["clef"]
    assert "https://d2:8001" in rows["clef"] and rows["clef"].count("Not monitored") == 1
    for name, row in rows.items():
        assert f'aria-label="RPM limit for {name}"' in row
        # The switches for chat models would do nothing here.
        for form in ("toggle-multimodal", "toggle-thinking", "toggle-tools", "update-metadata"):
            assert (form in row) is (name == "Org/Big-Model"), (name, form)
    # Speech endpoints resolve aliases, the decision and extraction ones do not.
    assert '<option value="kokoro"' in page and '<option value="clef"' not in page

    for name, limit in (("clef", 5), ("clairic", 6), ("kokoro", 7), ("whisper-x", 8)):
        r = await w.routes.set_model_rpm_limit(NS(), model_name=name, rpm_limit=str(limit), db=w.db)
        assert r.headers["location"] == "/admin/models?success=rpm_limit_set"
        assert await _limit_for(w, w.member, name) == limit
    page, rows = await _models_page(w, monkeypatch)
    assert 'value="5"' in rows["clef"] and "no server reports right now" not in page
    r = await w.routes.set_model_rpm_limit(NS(), model_name="nope", rpm_limit="5", db=w.db)
    assert "Model+not+found" in r.headers["location"]


async def test_what_a_server_reports_is_not_listed_twice(world):
    from backend.app.db import crud
    from backend.app.db.models import Backend, BackendEngine
    from backend.app.services.configured_models import get_configured_models

    speech = [Backend(name="t1", url="http://t1:8880", engine=BackendEngine.TTS),
              Backend(name="s1", url="http://s1:8000", engine=BackendEngine.STT)]
    # The URLs stay set when servers are registered; they are the fallback then.
    await crud.set_config(world.db, "voice.tts_url", "http://t1:8880")
    await crud.set_config(world.db, "voice.stt_url", "http://s1:8000")
    await crud.set_config(world.db, "voice.stt_model", "whisper-x")
    assert await get_configured_models(world.db, speech, ["kokoro", "Whisper-X"]) == {}
    # "whisper-1" counts as the name in the setting, also when the server
    # reports another one: without an entry its limit could not be set.
    models = await get_configured_models(world.db, speech, ["kokoro", "org/whisper-x-ct2"])
    assert list(models) == ["whisper-x"] and models["whisper-x"].servers[0].backend.name == "s1"
    # Registered but never reached: speech still goes to the URL, as "kokoro".
    models = await get_configured_models(world.db, speech, ["whisper-x"])
    assert list(models) == ["kokoro", "tts-1", "tts-1-hd"]


async def test_an_alias_of_a_speech_model_is_listed_as_that_model(world, monkeypatch):
    """It counts as that model, so a limit saved on the alias would do nothing."""
    from backend.app.core.telemetry import registry
    from backend.app.db import crud
    from backend.app.services.configured_models import get_configured_models

    aliases = {"tts-1": "kokoro", "tts-1-hd": "kokoro", "whisper-large-v3-turbo": "whisper-x"}
    monkeypatch.setattr(registry, "get_registry", lambda: NS(resolve_alias=lambda m: (aliases.get(m, m), None)))
    await crud.set_config(world.db, "voice.tts_url", "http://t:8880")
    await crud.set_config(world.db, "voice.stt_url", "http://s:8000")
    assert list(await get_configured_models(world.db, [])) == ["kokoro", "whisper-x"]


async def test_a_mistake_in_another_setting_does_not_take_the_models_page_down(world, monkeypatch):
    from backend.app.db import crud

    for key, value in {"decisions.fanout": "8x", "decisions.max_state_chars": [], "decisions.allowed_models": 5,
                       "decisions.upstreams": {"clef": {"url": "https://d:8001"}, "bad": 7}, "extract.upstreams": "x",
                       "voice.stt_url": "http://s:8000", "voice.stt_model": None}.items():
        await crud.set_config(world.db, key, value)
    await world.db.commit()
    _, rows = await _models_page(world, monkeypatch)
    assert list(rows) == ["clef", "Org/Big-Model", "whisper-large-v3-turbo"]


async def test_a_limit_can_be_removed_after_its_model_is_gone(world):
    """The rows go when no server reports the model; the limit stays, and an
    admin must still be able to clear it."""
    from backend.app.db import crud

    await crud.set_model_rpm_limit(world.db, "retired", 5)
    r = await world.routes.set_model_rpm_limit(NS(), model_name="retired", rpm_limit="", db=world.db)
    assert r.headers["location"].endswith("rpm_limit_removed")
    assert (await rl.load_rpm_settings(world.db)).models == {}


async def test_models_are_stored_once_whatever_the_spelling(world):
    from backend.app.db import crud

    await crud.set_model_rpm_limit(world.db, "other", 9)
    assert await crud.set_model_rpm_limit(world.db, "Org/Big-Model", 5) is None
    assert await crud.set_model_rpm_limit(world.db, "org/big-model", 6) == 5
    assert (await rl.load_rpm_settings(world.db)).models == {"other": 9, "org/big-model": 6}


async def test_default_group_and_person_limits_apply_at_once(world):
    """No copies: every change shows for existing members without a push."""
    w = world

    async def group(value):
        r = await w.routes.edit_group(
            NS(), group_id=w.staff.id, display_name="Staff", description=None, token_budget=0, rpm_limit=value,
            scheduler_weight=1, is_admin=None, is_auditor=None, api_key_expiry_days=45, max_api_keys=16, db=w.db)
        return r.headers["location"]

    async def person(value, group_id):
        r = await w.routes.edit_user(
            NS(), user_id=w.member.id, group_id=group_id, full_name=None, college=None, department=None,
            intended_use=None, rpm_limit_override=value, weight_override="", token_budget_override="", db=w.db)
        return r.headers["location"]

    assert await _limit_for(w, w.member) == 120
    assert await group("90") == "/admin/groups?success=updated"
    assert await _limit_for(w, w.member) == 90
    audit = await _audit(w.db)
    assert (audit.before_value["rpm_limit"], audit.after_value["rpm_limit"]) == (120, 90)

    await group("")  # the group follows the MindRouter default
    assert await _limit_for(w, w.member) == 60
    r = await w.routes.set_default_rpm(NS(), default_rpm="75", db=w.db)
    assert r.headers["location"] == "/admin/groups?success=default_rpm"
    assert await _limit_for(w, w.member) == 75
    assert await _limit_for(w, w.admin) == 1000  # a group with its own limit is untouched
    audit = await _audit(w.db)
    assert (audit.before_value, audit.after_value) == ({"default_rpm": 60}, {"default_rpm": 75})

    assert "success" in await person("300", w.staff.id)
    audit = await _audit(w.db)
    assert (audit.before_value["rpm_limit_override"], audit.after_value["rpm_limit_override"]) == (None, 300)
    await group("90")
    assert await _limit_for(w, w.member) == 300  # a group edit no longer wipes a person's own limit
    # The incident behind 2.9.130: moving someone must not leave the old limit.
    assert "success" in await person("", w.admins.id)
    assert await _limit_for(w, w.member) == 1000


async def test_bad_values_change_nothing(world):
    w = world
    assert "error=" in (await w.routes.set_default_rpm(NS(), default_rpm="", db=w.db)).headers["location"]
    r = await w.routes.edit_group(
        NS(), group_id=w.staff.id, display_name="Renamed", description=None, token_budget=0, rpm_limit="-1",
        scheduler_weight=1, is_admin=None, is_auditor=None, api_key_expiry_days=45, max_api_keys=16, db=w.db)
    assert "error=" in r.headers["location"]
    r = await w.routes.edit_user(
        NS(), user_id=w.member.id, group_id=w.admins.id, full_name=None, college=None, department=None,
        intended_use=None, rpm_limit_override="lots", weight_override="", token_budget_override="", db=w.db)
    assert "error=" in r.headers["location"]
    await w.db.commit()  # as get_async_db does after a redirect
    await w.db.refresh(w.staff)
    await w.db.refresh(w.member)
    assert (w.staff.display_name, w.staff.rpm_limit) == ("Staff", 120)
    assert w.member.group_id == w.staff.id


async def test_a_new_group_starts_on_the_default(world):
    from backend.app.db import crud

    r = await world.routes.create_group(
        NS(), name="new", display_name="New", description=None, token_budget=1, rpm_limit="", scheduler_weight=1,
        is_admin=None, is_auditor=None, api_key_expiry_days=45, max_api_keys=16, db=world.db)
    assert r.headers["location"] == "/admin/groups?success=created"
    assert (await crud.get_group_by_name(world.db, "new")).rpm_limit is None


async def test_only_admins_can_change_limits(world):
    world.who.id = world.member.id
    for auditor in (False, True):  # an auditor may look at the admin pages, not change them
        world.staff.is_auditor = auditor
        await world.db.commit()
        for r in (
            await world.routes.set_model_rpm_limit(NS(), model_name="Org/Big-Model", rpm_limit="1", db=world.db),
            await world.routes.set_default_rpm(NS(), default_rpm="1", db=world.db),
        ):
            assert r.headers["location"] == "/dashboard"
    world.who.id = None
    r = await world.routes.set_model_rpm_limit(NS(), model_name="Org/Big-Model", rpm_limit="1", db=world.db)
    assert r.headers["location"] == "/login"
    assert await rl.load_rpm_settings(world.db) == RpmSettings()


async def test_an_older_backup_keeps_peoples_own_limits(db):
    """Before 2.9.138 a quota row carried only a copy of the limit. The group's
    number to compare with is the one in the backup, not the live one."""
    from backend.app.db import crud
    from backend.app.db.models import Group, Quota, User

    db.add(Group(id=1, name="staff", display_name="Staff", token_budget=0, rpm_limit=60))
    await db.commit()
    people = {1: 200, 2: 1500, 3: 5}
    backup = {
        "groups": [{"id": 1, "name": "staff", "display_name": "Staff", "token_budget": 0, "rpm_limit": 200}],
        "users": [{"id": i, "username": f"u{i}", "email": f"u{i}@example.edu", "group_id": 1} for i in people],
        "quotas": [{"user_id": i, "rpm_limit": rpm} for i, rpm in people.items()],
    }
    crud._keep_legacy_rpm_limits(backup)
    assert [q.get("rpm_limit_override") for q in backup["quotas"]] == [None, 1500, 5]
    # A newer backup says what it means: null is "follows the group".
    newer = {**backup, "quotas": [{"user_id": 1, "rpm_limit": 30, "rpm_limit_override": None}]}
    crud._keep_legacy_rpm_limits(newer)
    assert newer["quotas"][0]["rpm_limit_override"] is None
    src = (_APP / "db" / "crud.py").read_text()
    assert "    _keep_legacy_rpm_limits(data)\n" in src[src.index("async def import_config_tables("):]


async def test_the_development_seed_script_creates_its_admin(db, monkeypatch, capsys):
    """The documented first step. It calls crud directly, so a changed
    signature there breaks it without any other test noticing."""
    import contextlib

    from sqlalchemy import select

    from backend.app.db.models import Quota, User

    spec = importlib.util.spec_from_file_location("seed_dev_data", _APP.parents[1] / "scripts" / "seed_dev_data.py")
    seed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seed)

    @contextlib.asynccontextmanager
    async def session():
        yield db

    monkeypatch.setattr(seed, "get_async_db_context", session)
    monkeypatch.setattr(seed.crud, "create_api_key", AsyncMock())
    await seed.seed_users()
    admin = (await db.execute(select(User))).scalar_one()
    quota = (await db.execute(select(Quota))).scalar_one()
    assert (admin.username, quota.user_id, quota.rpm_limit_override) == ("admin", admin.id, None)


def test_the_admin_api_tells_null_from_left_out():
    """PATCH {"rpm_limit": null} puts a group on the default; leaving it out keeps it."""
    from pydantic import ValidationError

    from backend.app.api.admin_api import CreateGroupRequest, UpdateGroupRequest

    assert UpdateGroupRequest(rpm_limit=None).model_dump(exclude_unset=True) == {"rpm_limit": None}
    assert UpdateGroupRequest(token_budget=5).model_dump(exclude_unset=True) == {"token_budget": 5}
    assert CreateGroupRequest(name="n", display_name="N").rpm_limit is None
    with pytest.raises(ValidationError):
        UpdateGroupRequest(rpm_limit=-1)


async def test_the_admin_api_logs_a_groups_limit_before_and_after(world, monkeypatch):
    from backend.app.api import admin_api

    monkeypatch.setattr(admin_api, "_get_client_ip", lambda request: "127.0.0.1")
    new = await admin_api.create_group(
        None, admin_api.CreateGroupRequest(name="lab", display_name="Lab", rpm_limit=0), admin=world.admin, db=world.db
    )
    assert (await _audit(world.db)).after_value["rpm_limit"] == 0
    await admin_api.update_group(
        new["id"], None, admin_api.UpdateGroupRequest(rpm_limit=None), admin=world.admin, db=world.db
    )
    audit = await _audit(world.db)
    assert (audit.before_value, audit.after_value) == ({"rpm_limit": 0}, {"rpm_limit": None})


def test_the_api_reference_explains_null_and_zero():
    from backend.app.api.admin_api import CreateGroupRequest, UpdateGroupRequest
    from backend.app.api.me_api import LimitsResponse

    for model, name in ((CreateGroupRequest, "rpm_limit"), (UpdateGroupRequest, "rpm_limit"), (LimitsResponse, "rpm_limit")):
        assert "0 = no limit" in model.model_json_schema()["properties"][name]["description"]
    assert "on top of rpm_limit" in LimitsResponse.model_json_schema()["properties"]["model_rpm_limits"]["description"]


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------


def _sources():
    return [p for p in _APP.rglob("*.py") if "tests" not in p.parts and "versions" not in p.parts]


def test_every_admission_check_passes_the_model():
    """A call without it silently ignores the model's limit. The one exception
    is moderations, where the gateway picks the model, not the caller."""
    calls, missing, enforced = 0, [], []
    for path in _sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("_check_quota", "_shared_quota_check"):
                calls += 1
                model = next((k.value for k in node.keywords if k.arg == "model"), None)
                if model is None:
                    missing.append((path.name, name))
                elif path.name == "voice_api.py":  # it does not resolve aliases for routing
                    assert ast.unparse(model).startswith("real_model_name("), ast.unparse(model)
            elif name == "enforce_rpm":
                enforced.append((path.name, len(node.args)))
    # Exact, so that a check lost in a merge is noticed. Some endpoints, such as
    # the Images page, have no other one.
    assert calls == 26
    assert missing == [("v1_openai.py", "_shared_quota_check")]
    assert len(enforced) == 5 and all(args == 4 for _, args in enforced), enforced


def test_a_scanned_pdf_uploaded_in_chat_counts_as_a_request():
    src = (_APP / "dashboard" / "chat.py").read_text()
    call = src[src.index("await enforce_rpm("):]
    assert src.count("await enforce_rpm(") == 1
    assert 'real_model_name(ocr_config["model"])' in call[:call.index("ocr_result = await perform_ocr(")]


def test_the_admin_forms_send_what_the_routes_read():
    """A renamed field reads as blank, which removes the limit; so does a
    stored 0 ("no limit") that the form shows as blank."""
    pages = _APP / "dashboard" / "templates" / "admin"
    user, groups, models = ((pages / f).read_text() for f in ("user_detail.html", "groups.html", "models.html"))
    assert 'name="rpm_limit_override"' in user
    assert "stats.quota.rpm_limit_override is not none else ''" in user
    assert groups.count('name="rpm_limit"') == 2 and 'name="default_rpm"' in groups
    assert "group.rpm_limit if group.rpm_limit is not none else ''" in groups
    forms = [f[:f.index("</form>")] for f in models.split('action="/admin/models/set-rpm-limit"')[1:]]
    assert len(forms) == 3 and all('name="rpm_limit"' in f and 'name="model_name"' in f for f in forms)
    for source in ("user", "group", "default"):  # where the person's limit comes from
        assert f'"{source}": "' in user


@pytest.mark.parametrize("rel", ["api/video_api.py", "api/mesh_api.py"])
def test_a_job_submit_counts_as_a_request_before_reserving_tokens(rel):
    src = (_APP / rel).read_text()
    call = "await enforce_rpm(user, await crud.get_user_quota(db, user.id), api_key, model)"
    assert src.count(call) == 1
    assert src.index(call) < src.index(".reserve_")


def test_the_limit_is_resolved_in_one_place():
    """No module may read the group's limit, or the retired copy on the quota
    row, to decide anything, and nothing may copy it again."""
    for path in [*_sources(), *(_APP.parents[1] / "scripts").glob("*.py")]:
        src = path.read_text()
        assert "quota.rpm_limit " not in src and "quota.rpm_limit\n" not in src, path.name
        assert "rpm_limit=group.rpm_limit" not in src, path.name
        if path.name != "rpm_limits.py":
            assert "await check_rpm(" not in src, f"{path.name} counts requests itself; use enforce_rpm()"


def test_migration_keeps_every_effective_limit():
    mig = next((_APP / "db" / "migrations" / "versions").glob("*_098_*.py")).read_text()
    assert re.search(r'^revision = "098"', mig, re.M) and re.search(r'^down_revision = "092"', mig, re.M)
    up, down = mig[mig.index("def upgrade"):mig.index("def downgrade")], mig[mig.index("def downgrade"):]
    # Someone on their group's number inherits it; anyone else keeps theirs.
    assert "SET q.rpm_limit_override = q.rpm_limit" in up and "WHERE q.rpm_limit <> g.rpm_limit" in up
    # A group can be put on the default, and going back gives it a number again
    # before the column stops accepting none.
    assert "MODIFY COLUMN rpm_limit INT NULL" in up
    assert (down.index("WHERE rpm_limit IS NULL") < down.index("MODIFY COLUMN rpm_limit INT NOT NULL")
            < down.index("COALESCE(q.rpm_limit_override, g.rpm_limit)"))
    # Safe to run again after a failure part-way.
    assert "ADD COLUMN IF NOT EXISTS rpm_limit_override" in up
    # The previous release reads the old column on every request.
    assert "DROP COLUMN" not in up
    assert "COALESCE(q.rpm_limit_override, g.rpm_limit)" in down


def test_settings_fit_the_config_table():
    """app_config.key is VARCHAR(100), description VARCHAR(255)."""
    assert max(len(rl.DEFAULT_RPM_KEY), len(rl.MODEL_RPM_KEY)) <= 100
    crud = (_APP / "db" / "crud.py").read_text()
    body = crud[crud.index("async def set_model_rpm_limit("):]
    assert len(re.search(r'description="([^"]+)"', body).group(1)) <= 255
    assert json.loads(json.dumps({"Org/Big-Model": 20})) == {"Org/Big-Model": 20}
