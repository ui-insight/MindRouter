############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_paid_usage_lifecycle.py: deleting a user keeps their charges, and
#     a paid model is refused before a stream starts
#
############################################################

"""Paid usage outlives its user; refusals are real HTTP errors."""

import decimal
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI, HTTPException

pytest.importorskip("aiosqlite")


@pytest.fixture
async def db():
    from sqlalchemy import event
    from sqlalchemy.dialects.mysql import MEDIUMTEXT
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.db.models import Base

    # The whole schema is needed (delete_user touches most of it).
    compiles(MEDIUMTEXT, "sqlite")(lambda *_a, **_k: "TEXT")
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _fk_on(conn, _record):
        conn.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        yield session
    await engine.dispose()


async def test_deleting_a_user_keeps_their_charges_and_names_them(db):
    from sqlalchemy import func, select

    from backend.app.db import crud
    from backend.app.db.models import (
        AllowedDeviceApp, ApiKey, DeviceLinkRequest, Group, PaidKeyRequest, PaidUsage, User,
    )

    group = Group(name="students", display_name="Students", token_budget=1, rpm_limit=30)
    db.add(group)
    await db.flush()
    gone = await crud.create_user(db=db, username="gone", email="gone@x.edu", group_id=group.id)
    stays = await crud.create_user(db=db, username="stays", email="stays@x.edu", group_id=group.id)
    keys = {}
    for user in (gone, stays):
        keys[user.id] = await crud.create_api_key(db, user.id, f"hash-{user.id}", "mr2_x", "k")
        await crud.record_paid_usage(
            db, user_id=user.id, api_key_id=keys[user.id].id, model="m",
            prompt_tokens=1_000_000, completion_tokens=0,
            price_per_million_prompt=decimal.Decimal("3"),
            price_per_million_completion=decimal.Decimal("0"),
            request_uuid=f"uuid-{user.id}",
        )
    soon = datetime.now(timezone.utc) + timedelta(hours=1)
    link = await crud.create_device_link_request(db, "laptop", "macos", "tok", soon)
    await crud.approve_device_link_request(db, link.id, gone.id, claim_expires_at=soon)
    link.api_key_id = keys[gone.id].id
    app = await crud.create_allowed_device_app(db, "cli", "CLI")
    app.created_by = gone.id
    request = PaidKeyRequest(
        user_id=stays.id, api_key_id=keys[stays.id].id, billing_account_code="A-1",
        reviewed_by=gone.id,
    )
    db.add(request)
    await db.commit()
    gone_id, stays_id, app_id, request_id = gone.id, stays.id, app.id, request.id

    await crud.delete_user(db, gone_id)
    await db.commit()
    db.expire_all()

    users = (await db.execute(select(User.id))).scalars().all()
    assert users == [stays_id]
    assert (await db.execute(select(ApiKey.user_id))).scalars().all() == [stays_id]
    assert (await db.execute(select(func.count(DeviceLinkRequest.id)))).scalar() == 0
    assert (await db.get(AllowedDeviceApp, app_id)).created_by is None
    assert (await db.get(PaidKeyRequest, request_id)).reviewed_by is None
    assert (await db.execute(select(func.count(PaidUsage.id)))).scalar() == 2

    now = datetime.now(timezone.utc)
    rows = await crud.get_paid_usage_for_period(db, now - timedelta(days=1), now + timedelta(days=1))
    assert {(r["user_id"], r["billed_to"]) for r in rows} == {
        (None, "gone <gone@x.edu>"), (stays_id, None)}
    assert sum(r["cost_usd"] for r in rows) == decimal.Decimal("6")


@pytest.mark.parametrize("module,path,body", [
    ("v1_openai", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("v1_openai", "/v1/completions", {"prompt": "hi"}),
    ("ollama_api", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
    ("ollama_api", "/api/generate", {"prompt": "hi"}),
    ("anthropic_api", "/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}),
    ("responses_api", "/v1/responses", {"input": "hi"}),
])
async def test_a_paid_model_is_refused_before_the_stream_starts(monkeypatch, module, path, body):
    import importlib

    import httpx

    from backend.app.api.auth import authenticate_request
    from backend.app.db.session import get_async_db

    mod = importlib.import_module(f"backend.app.api.{module}")
    registry = MagicMock()
    registry.resolve_alias = MagicMock(side_effect=lambda m: (m, None))
    registry.get_backends_with_model = AsyncMock(return_value=[])
    service = MagicMock(enforce_prompt_dlp=AsyncMock(), _check_quota=AsyncMock())
    monkeypatch.setattr(mod, "get_registry", lambda: registry)
    monkeypatch.setattr(mod, "model_availability", AsyncMock(return_value=mod.AVAILABLE))
    monkeypatch.setattr(mod, "InferenceService", lambda db: service)
    gate = AsyncMock(side_effect=HTTPException(status_code=403, detail="Model 'm' is a paid model."))
    monkeypatch.setattr(mod, "check_paid_model_access", gate)

    app = FastAPI()
    app.include_router(mod.router)
    app.dependency_overrides[authenticate_request] = lambda: (
        SimpleNamespace(id=1, group=None), SimpleNamespace(id=2, is_paid=False))
    app.dependency_overrides[get_async_db] = lambda: AsyncMock()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        res = await client.post(path, json={"model": "m", "stream": True, **body})
    assert res.status_code == 403, res.text
    assert "paid model" in json.dumps(res.json())
    gate.assert_awaited_once()
    service.stream_chat_completion.assert_not_called()
    service.stream_ollama_chat.assert_not_called()
    service.stream_ollama_generate.assert_not_called()
