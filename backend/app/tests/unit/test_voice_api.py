############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_voice_api.py: Unit tests for the helpers of the public
#     TTS/STT API
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The request model, the shared limits check, and the record that
/v1/moderations writes. The endpoints themselves are in test_speech.py."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

from backend.app.api import voice_api
from backend.app.db.models import Modality
from backend.app.services import key_usage
from backend.app.tests.voice_harness import STT_MODEL, client_for, make_voice_env


# -- TTSRequest ---------------------------------------------------------------


def test_the_defaults():
    r = voice_api.TTSRequest(input="Hello world")
    assert (r.model, r.voice, r.response_format, r.speed) == ("kokoro", "af_heart", "mp3", 1.0)


@pytest.mark.parametrize("speed,ok", [(0.25, True), (4.0, True), (0.1, False), (5.0, False)])
def test_speed_has_bounds(speed, ok):
    if ok:
        assert voice_api.TTSRequest(input="Test", speed=speed).speed == speed
    else:
        with pytest.raises(ValueError):
            voice_api.TTSRequest(input="Test", speed=speed)


def test_the_text_is_required():
    with pytest.raises(ValueError):
        voice_api.TTSRequest()


# -- the limits check, shared with decisions, extraction and moderation -------


@pytest.fixture
def limits(monkeypatch):
    env = SimpleNamespace(
        crud=SimpleNamespace(reset_quota_if_needed=AsyncMock(), get_user_quota=AsyncMock()),
        rpm=AsyncMock(), uses=[])
    monkeypatch.setattr(voice_api, "crud", env.crud)
    monkeypatch.setattr(voice_api, "enforce_rpm", env.rpm)
    monkeypatch.setattr(key_usage, "record", env.uses.append)
    return env


def _user(budget=1000):
    return SimpleNamespace(id=1, group=SimpleNamespace(token_budget=budget) if budget is not None else None)


@pytest.mark.parametrize("used,budget,ok", [(999, 1000, True), (1000, 1000, False), (99999, None, True)])
async def test_the_budget(limits, used, budget, ok):
    limits.crud.get_user_quota.return_value = MagicMock(token_budget_override=None, tokens_used=used)
    if ok:
        await voice_api._check_quota(AsyncMock(), _user(budget), SimpleNamespace(id=42))
        assert limits.uses == [42]
    else:
        with pytest.raises(HTTPException) as e:
            await voice_api._check_quota(AsyncMock(), _user(budget), SimpleNamespace(id=42))
        assert e.value.status_code == 429 and limits.uses == []


async def test_no_quota_row_yet(limits):
    limits.crud.get_user_quota.return_value = None
    await voice_api._check_quota(AsyncMock(), _user())


async def test_the_model_reaches_the_rpm_check(limits):
    """A speech model's own RPM limit applies only if its name is passed on."""
    quota = limits.crud.get_user_quota.return_value = MagicMock(token_budget_override=None, tokens_used=0)
    user, key = _user(), SimpleNamespace(id=42)
    await voice_api._check_quota(AsyncMock(), user, key, model="kokoro")
    limits.rpm.assert_awaited_once_with(user, quota, key, "kokoro")


async def test_a_refused_request_is_no_use_of_the_key(limits):
    limits.crud.get_user_quota.return_value = None
    limits.rpm.side_effect = HTTPException(status_code=429)
    with pytest.raises(HTTPException):
        await voice_api._check_quota(AsyncMock(), _user(), SimpleNamespace(id=42))
    assert limits.uses == []


# -- the record of a moderation request ---------------------------------------


async def _record(monkeypatch, **kwargs):
    crud = SimpleNamespace(**{name: AsyncMock() for name in (
        "create_request", "update_request_completed", "update_request_failed", "update_quota_usage",
        "incr_quota_redis")})
    crud.create_request.return_value = SimpleNamespace(id=99)
    monkeypatch.setattr(voice_api, "crud", crud)
    db = AsyncMock()
    request = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={"user-agent": "test/1.0"})
    await voice_api._record_and_complete(
        db, _user(), SimpleNamespace(id=42), request, endpoint="/v1/moderations", modality=Modality.CHAT,
        model="judge", **kwargs)
    db.commit.assert_awaited_once()
    return crud, db


async def test_a_success_is_recorded_and_charged(monkeypatch):
    crud, db = await _record(monkeypatch, token_cost=100)
    row = crud.create_request.await_args.kwargs
    assert (row["user_id"], row["api_key_id"], row["client_ip"], row["user_agent"]) == (1, 42, "127.0.0.1", "test/1.0")
    crud.update_request_completed.assert_awaited_once_with(
        db, 99, prompt_tokens=100, completion_tokens=0, tokens_estimated=True)
    crud.update_quota_usage.assert_awaited_once_with(db, 1, 100)
    crud.incr_quota_redis.assert_awaited_once_with(1, 100)


async def test_a_failure_is_recorded_and_free(monkeypatch):
    crud, db = await _record(monkeypatch, token_cost=0, error_message="no judge")
    crud.update_request_failed.assert_awaited_once_with(db, 99, "no judge")
    for name in ("update_request_completed", "update_quota_usage", "incr_quota_redis"):
        getattr(crud, name).assert_not_awaited()


# -- what the endpoints check first -------------------------------------------


@pytest.mark.parametrize("name", [None, "", "whisper-1", "Whisper", "gpt-4o-transcribe", "default-stt"])
async def test_openai_names_mean_the_configured_model(monkeypatch, name):
    """Sent as they are, the Whisper server answers 404: every client that
    follows OpenAI's names was broken while the page's microphone worked."""
    env = make_voice_env(monkeypatch, upstream=lambda request: httpx.Response(200, json={"text": "ok"}))
    async with client_for(env.app) as client:
        r = await client.post("/v1/audio/transcriptions", files={"file": ("a.mp3", b"x", "audio/mpeg")},
                              data={} if name is None else {"model": name})
    assert r.status_code == 200 and env.rows[0]["model"] == STT_MODEL


@pytest.mark.parametrize("path,body", [
    ("/v1/audio/speech", {"json": {"input": "Hi", "model": "<script>"}}),
    ("/v1/audio/speech", {"json": {"input": "   "}}),
    ("/v1/audio/transcriptions", {"files": {"file": ("a.mp3", b"x")}, "data": {"model": "a b"}}),
    ("/v1/audio/transcriptions", {"files": {"file": ("a.mp3", b"x")}, "data": {"response_format": "pdf"}}),
])
async def test_bad_requests_are_400_and_not_recorded(monkeypatch, path, body):
    env = make_voice_env(monkeypatch, upstream=lambda request: 1 / 0)
    async with client_for(env.app) as client:
        assert (await client.post(path, **body)).status_code == 400
    assert env.rows == []
