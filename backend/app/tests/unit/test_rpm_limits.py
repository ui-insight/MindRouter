"""Requests-per-minute limits: MindRouter default, group, person, model, key.

core/rpm_limits.py is the only place a limit is resolved. The rule under test:

    API key's own  >  model  >  person  >  group  >  MindRouter-wide default

with 0 meaning "no limit", every limit counted per person, and a model with its
own limit counted apart from the person's other traffic.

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
from backend.app.core.rpm_limits import RpmSettings

_APP = Path(__file__).resolve().parents[2]


def _user(group_rpm=60, uid=7, has_group=True):
    return NS(id=uid, group=NS(rpm_limit=group_rpm) if has_group else None)


def _quota(override=None):
    return NS(rpm_limit_override=override)


def _key(rpm=None):
    return NS(rpm_limit=rpm)


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize("key,model,person,group,expected", [
    # Falling through, one level at a time.
    (None, None, None, None, (45, "default")),
    (None, None, None, 60, (60, "group")),
    (None, None, 80, 60, (80, "user")),
    (None, 20, 80, 60, (20, "model")),
    (5, 20, 80, 60, (5, "api_key")),
    # A group goes above or below the default, a model above or below the group.
    (None, None, None, 10, (10, "group")),
    (None, 600, None, 60, (600, "model")),
    # 0 is a setting ("no limit"), not "unset"...
    (None, None, None, 0, (0, "group")),
    (None, None, 0, 60, (0, "user")),
    (None, 0, 80, 60, (0, "model")),
    # ...except on a key, where it has always meant "not set".
    (0, 20, None, 60, (20, "model")),
])
def test_the_first_level_that_is_set_wins(key, model, person, group, expected):
    settings = RpmSettings(default=45, models={} if model is None else {"m": model})
    rule = rl.resolve_rpm(_user(group), _quota(person), _key(key), "m", settings)
    assert (rule.limit, rule.source) == expected


def test_the_model_has_the_final_say_for_admins_too():
    """An admin group's 1000 does not lift a large model's 20."""
    rule = rl.resolve_rpm(_user(1000), _quota(1500), _key(), "big", RpmSettings(models={"big": 20}))
    assert rule.limit == 20


def test_a_missing_quota_row_group_or_key_still_gets_a_limit():
    settings = RpmSettings(default=45)
    assert rl.resolve_rpm(_user(60), None, None, "m", settings).limit == 60
    assert rl.resolve_rpm(_user(has_group=False), None, None, None, settings).limit == 45


def test_model_names_match_without_regard_to_case():
    settings = RpmSettings(models={"Qwen/Qwen3-Embedding-8B": 600})
    assert settings.for_model("qwen/qwen3-embedding-8b") == 600
    assert settings.for_model("qwen/qwen3") is None
    assert settings.for_model(None) is None


def test_only_a_model_with_its_own_limit_gets_its_own_count():
    settings = RpmSettings(models={"Small": 600})
    bucket = lambda model, key=None: rl.resolve_rpm(_user(), None, _key(key), model, settings).bucket  # noqa: E731
    assert bucket("Small") == bucket("small") == "user:7:model:small"
    assert bucket("other") == bucket(None) == "user:7"
    assert bucket("Small", key=5) == "user:7"  # a key's limit covers everything it does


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


async def test_a_small_model_allows_more_than_the_group_and_a_large_one_less(limits):
    limits(models={"small": 9, "big": 2})
    user = _user(group_rpm=5)
    assert await _allowed(12, user, "small") == 9
    assert await _allowed(12, user, "big") == 2
    # Neither used up the general limit, which the other models share.
    assert await _allowed(3, user, "a") == 3
    assert await _allowed(12, user, "b") == 2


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


async def test_no_limit_means_no_counting(limits):
    limits(models={"free": 0})
    assert await _allowed(200, _user(group_rpm=1), "free") == 200
    assert await _allowed(200, _user(group_rpm=0), "other") == 200


async def test_the_refusal_keeps_the_sentence_clients_parse_and_names_the_model(limits):
    limits(models={"big": 1})
    user = _user(group_rpm=1)
    await rl.enforce_rpm(user, None, None, "big")
    with pytest.raises(HTTPException) as exc:
        await rl.enforce_rpm(user, None, None, "big")
    assert exc.value.detail == (
        "Rate limit exceeded: 1 requests per minute (current: 1). This limit applies to the model 'big'."
    )
    await rl.enforce_rpm(user, None, None, "other")
    with pytest.raises(HTTPException) as exc:
        await rl.enforce_rpm(user, None, None, "other")
    assert exc.value.detail == "Rate limit exceeded: 1 requests per minute (current: 1)"


async def test_job_endpoints_enforce_only_a_models_own_limit(limits):
    """Video and 3D never had a general RPM limit and do not gain one."""
    limits(default=1, models={"video": 2})
    user = _user(group_rpm=1)
    for _ in range(5):
        await rl.enforce_model_rpm(user, _key(), "mesh")
    await rl.enforce_model_rpm(user, _key(), "video")
    await rl.enforce_model_rpm(user, _key(), "video")
    with pytest.raises(HTTPException):
        await rl.enforce_model_rpm(user, _key(), "video")


async def test_a_keys_own_limit_covers_its_jobs_too(limits):
    limits(models={"video": 1})
    user, key = _user(), _key(3)
    for _ in range(3):
        await rl.enforce_model_rpm(user, key, "video")
    with pytest.raises(HTTPException) as exc:
        await rl.enforce_model_rpm(user, key, "mesh")
    assert "3 requests per minute" in exc.value.detail
    # A request that was counted on its way in is not charged to the key again.
    await rl.enforce_model_rpm(user, key, "video", counted=True)


# --------------------------------------------------------------------------
# The chat endpoints, over HTTP
# --------------------------------------------------------------------------


@pytest.fixture
def client(limits, monkeypatch):
    """The real routers and quota check; only the model's answer is faked."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from backend.app.api import anthropic_api, ollama_api, v1_openai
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
    for module in (v1_openai, anthropic_api, ollama_api):
        monkeypatch.setattr(module, "get_registry", registry.get_registry)
        monkeypatch.setattr(module, "model_availability", AsyncMock(return_value=module.AVAILABLE))
        app.include_router(module.router)
    app.dependency_overrides[authenticate_request] = lambda: (_user(), NS(id=1, rpm_limit=None))
    app.dependency_overrides[get_async_db] = lambda: None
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
    assert "1 requests per minute" in second.text and "the model 'big'" in second.text


# --------------------------------------------------------------------------
# Stored settings
# --------------------------------------------------------------------------


def test_nothing_stored_means_the_built_in_default():
    assert rl.parse_settings(None, None) == RpmSettings(default=60, models={})


def test_one_bad_entry_does_not_disable_the_others():
    s = rl.parse_settings("abc", {"a": 5, "b": -1, "c": "9", "d": True, "e": None, "": 3, "f": 0, "g": 10**9})
    assert s == RpmSettings(default=60, models={"a": 5, "f": 0})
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


async def test_settings_are_cached_and_survive_a_database_outage(monkeypatch):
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
        return state.settings

    monkeypatch.setattr(session, "get_async_db_context", _Ctx)
    monkeypatch.setattr(rl, "load_rpm_settings", load)
    monkeypatch.setattr(rl.time, "monotonic", lambda: state.now)
    monkeypatch.setattr(rl, "_settings_cache", None)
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
        state.reads, state.now = 0, state.now + 31
        await asyncio.gather(*[rl.get_rpm_settings() for _ in range(40)])
        assert state.reads == 1  # one request refreshes, not all 40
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
    for name in ("groups", "users", "quotas", "app_config", "admin_audit_log", "nodes", "backends", "models"):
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
    return rl.resolve_rpm(user, quota, None, model, await rl.load_rpm_settings(w.db)).limit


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
    assert await _limit_for(world, world.member, "Org/Big-Model") == 500

    assert await save("") == "/admin/models?success=rpm_limit_removed"
    assert await _limit_for(world, world.member, "Org/Big-Model") == 120

    assert "error=RPM+limit+must+be" in await save("fast")
    assert "Model+not+found" in await save("5", name="nope")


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
    assert (await _audit(w.db)).after_value["rpm_limit"] == 90

    await group("")  # the group follows the MindRouter default
    assert await _limit_for(w, w.member) == 60
    r = await w.routes.set_default_rpm(NS(), default_rpm="75", db=w.db)
    assert r.headers["location"] == "/admin/groups?success=default_rpm"
    assert await _limit_for(w, w.member) == 75
    assert await _limit_for(w, w.admin) == 1000  # a group with its own limit is untouched
    assert (await _audit(w.db)).after_value == {"default_rpm": 75}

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
    await world.routes.set_model_rpm_limit(NS(), model_name="Org/Big-Model", rpm_limit="1", db=world.db)
    await world.routes.set_default_rpm(NS(), default_rpm="1", db=world.db)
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
    assert "counted separately" in LimitsResponse.model_json_schema()["properties"]["model_rpm_limits"]["description"]


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------


def _sources():
    return [p for p in _APP.rglob("*.py") if "tests" not in p.parts and "versions" not in p.parts]


def test_every_admission_check_passes_the_model():
    """A call without it silently ignores the model's limit. The one exception
    is moderations, where the gateway picks the model, not the caller."""
    calls, missing = 0, []
    for path in _sources():
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if name in ("_check_quota", "_shared_quota_check"):
                calls += 1
                if not any(k.arg == "model" for k in node.keywords):
                    missing.append((path.name, name))
    assert calls >= 18
    assert missing == [("v1_openai.py", "_shared_quota_check")]


@pytest.mark.parametrize("rel", ["api/video_api.py", "api/mesh_api.py"])
def test_job_endpoints_check_the_model_limit_before_reserving_tokens(rel):
    src = (_APP / rel).read_text()
    assert "await enforce_model_rpm(user, api_key, model)" in src
    assert src.index("await enforce_model_rpm(") < src.index(".reserve_")


def test_the_limit_is_resolved_in_one_place():
    """No module may read the group's limit, or the retired copy on the quota
    row, to decide anything, and nothing may copy it again."""
    for path in [*_sources(), *(_APP.parents[1] / "scripts").glob("*.py")]:
        src = path.read_text()
        assert "quota.rpm_limit " not in src and "quota.rpm_limit\n" not in src, path.name
        assert "rpm_limit=group.rpm_limit" not in src, path.name
        if path.name != "rpm_limits.py":
            assert "check_rpm(f\"" not in src, f"{path.name} counts requests itself; use enforce_rpm()"


def test_migration_keeps_every_effective_limit():
    mig = next((_APP / "db" / "migrations" / "versions").glob("*_098_*.py")).read_text()
    assert re.search(r'^revision = "098"', mig, re.M) and re.search(r'^down_revision = "092"', mig, re.M)
    up, down = mig[mig.index("def upgrade"):mig.index("def downgrade")], mig[mig.index("def downgrade"):]
    # Someone on their group's number inherits it; anyone else keeps theirs.
    assert "SET q.rpm_limit_override = q.rpm_limit" in up and "WHERE q.rpm_limit <> g.rpm_limit" in up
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
