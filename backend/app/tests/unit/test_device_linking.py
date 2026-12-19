############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_device_linking.py: the device link flow over HTTP, against a
#     real (in-memory) schema
#
############################################################

"""Device linking: request -> sign in -> approve -> claim."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("aiosqlite")

API = "/api/v1/device-link"
DEVICE = {"device_name": "My laptop", "platform": "macos"}


@pytest.fixture
async def env(monkeypatch):
    import httpx
    from fastapi import FastAPI
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from sqlalchemy.pool import StaticPool

    from backend.app.api import device_linking
    from backend.app.dashboard import routes
    from backend.app.db import crud
    from backend.app.db.models import Base, Group
    from backend.app.db.session import get_async_db
    from backend.app.security import rate_limits

    # Its BigInteger key does not autoincrement in SQLite; record calls instead.
    audit = AsyncMock()
    monkeypatch.setattr(crud, "log_admin_action", audit)
    rate_limits.reset_local_limiter()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    names = ("groups", "users", "quotas", "app_config", "apps", "api_keys",
             "device_link_requests", "allowed_device_apps")
    async with engine.begin() as conn:
        await conn.run_sync(lambda s: Base.metadata.create_all(
            s, tables=[Base.metadata.tables[n] for n in names]))
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def _db():
        async with sessions() as session:
            yield session

    app = FastAPI()
    app.include_router(device_linking.router)
    app.include_router(routes.dashboard_router)
    app.dependency_overrides[get_async_db] = _db

    async with sessions() as db:
        group = Group(name="students", display_name="Students", token_budget=1, rpm_limit=30,
                      max_api_keys=2, api_key_expiry_days=7)
        db.add(group)
        await db.flush()
        user = await crud.create_user(db=db, username="u1", email="u1@x.edu", group_id=group.id)
        await db.commit()
        user_id = user.id

    class Env:
        pass

    e = Env()
    e.sessions, e.user_id, e.routes, e.audit = sessions, user_id, routes, audit
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as device, \
            httpx.AsyncClient(transport=transport, base_url="http://test") as browser:
        e.device, e.browser = device, browser
        yield e
    await engine.dispose()


def _sign_in(env):
    env.browser.cookies.set(
        "mindrouter_session", env.routes._get_session_serializer().dumps(env.user_id))


async def _request(env, **extra):
    res = await env.device.post(f"{API}/request", json={**DEVICE, **extra})
    assert res.status_code == 200, res.text
    return res.json()


async def _approve(env, link):
    _sign_in(env)
    return await env.browser.post(f"/dashboard/device-link/{link['approval_token']}/approve")


async def _claim(env, link, code=None):
    return await env.device.post(
        f"{API}/{link['approval_token']}/claim", json={"device_code": code or link["device_code"]})


async def _status(env, link):
    return (await env.device.get(f"{API}/{link['approval_token']}/status")).json()["status"]


async def _age(env, link):
    """Move the request's deadline into the past."""
    from backend.app.db import crud

    async with env.sessions() as db:
        req = await crud.get_device_link_request_by_token(db, link["approval_token"])
        req.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        await db.commit()


class TestClaim:
    async def test_the_device_gets_a_working_key_once(self, env):
        from sqlalchemy import select

        from backend.app.db.models import ApiKey
        from backend.app.security.api_keys import _verify_key_hash

        link = await _request(env)
        assert await _status(env, link) == "pending"
        page = await _approve(env, link)
        assert page.status_code == 200
        assert await _status(env, link) == "approved"

        res = await _claim(env, link)
        assert res.status_code == 200, res.text
        key = res.json()["api_key"]
        assert key not in page.text
        async with env.sessions() as db:
            (row,) = (await db.execute(select(ApiKey))).scalars().all()
        assert row.user_id == env.user_id and row.name == "Device: My laptop"
        assert _verify_key_hash(key, row.key_hash)
        left = row.expires_at.replace(tzinfo=timezone.utc) - datetime.now(timezone.utc)
        assert timedelta(days=6) < left <= timedelta(days=7)          # the group's setting

        assert (await _claim(env, link)).status_code == 409           # once only
        actions = [c.kwargs["action"] for c in env.audit.await_args_list]
        assert actions == ["device_link.approve", "apikey.create"]

    async def test_the_approval_url_alone_cannot_claim(self, env):
        link = await _request(env)
        await _approve(env, link)
        assert link["device_code"] not in link["approval_url"]
        assert (await _claim(env, link, link["approval_token"])).status_code == 404
        assert (await _claim(env, link)).status_code == 200           # the device still can

    async def test_nothing_to_claim_before_approval_or_after_denial(self, env):
        link = await _request(env)
        assert (await _claim(env, link)).status_code == 409
        _sign_in(env)
        await env.browser.post(f"/dashboard/device-link/{link['approval_token']}/deny")
        assert await _status(env, link) == "denied"
        assert (await _claim(env, link)).status_code == 409

    async def test_an_unclaimed_approval_lapses(self, env):
        link = await _request(env)
        await _approve(env, link)
        await _age(env, link)
        assert await _status(env, link) == "expired"
        assert (await _claim(env, link)).status_code == 410

    async def test_the_group_key_limit_holds_at_claim_time(self, env):
        links = [await _request(env) for _ in range(3)]
        for link in links:
            await _approve(env, link)
        assert [(await _claim(env, link)).status_code for link in links] == [200, 200, 403]

    async def test_a_long_device_name_fits_the_key_name(self, env):
        link = await _request(env, device_name="d" * 200)
        await _approve(env, link)
        assert (await _claim(env, link)).status_code == 200


class TestRequest:
    async def _allow(self, env, slug, active=True):
        from backend.app.db import crud

        async with env.sessions() as db:
            app = await crud.create_allowed_device_app(db, slug, slug)
            app.is_active = active
            await db.commit()

    async def test_the_allowlist_cannot_be_skipped_by_omitting_the_slug(self, env):
        await _request(env)                                           # an empty list is open
        await self._allow(env, "good")
        await self._allow(env, "off", active=False)
        for body, code in (({}, 403), ({"app_slug": "nope"}, 403), ({"app_slug": "off"}, 403),
                           ({"app_slug": "good"}, 200)):
            res = await env.device.post(f"{API}/request", json={**DEVICE, **body})
            assert res.status_code == code, body

    async def test_requests_are_rate_limited(self, env):
        codes = [(await env.device.post(f"{API}/request", json=DEVICE)).status_code for _ in range(11)]
        assert codes == [200] * 10 + [429]


class TestBrowser:
    async def test_signing_in_returns_to_the_request(self, env):
        link = await _request(env)
        path = f"/dashboard/device-link/{link['approval_token']}"
        res = await env.browser.get(path)
        assert res.status_code == 302 and res.headers["location"] == "/login"

        _sign_in(env)
        res = await env.browser.get("/dashboard")                     # where every sign-in lands
        assert res.status_code == 302 and res.headers["location"] == path
        assert "mindrouter_device_link" not in env.browser.cookies    # once
        page = await env.browser.get(path)
        assert page.status_code == 200 and "My laptop" in page.text and "(7 days)" in page.text

    async def test_login_sends_a_signed_in_visitor_on(self, env):
        link = await _request(env)
        await env.browser.get(f"/dashboard/device-link/{link['approval_token']}")
        _sign_in(env)  # e.g. signed in in another tab
        res = await env.browser.get("/login")
        assert res.status_code == 302 and res.headers["location"] == "/dashboard"
        res = await env.browser.get("/dashboard")
        assert res.headers["location"] == f"/dashboard/device-link/{link['approval_token']}"
        # An error (a failed SSO attempt, say) is still shown.
        assert (await env.browser.get("/login?error=x")).status_code == 200

    async def test_the_cookie_cannot_redirect_elsewhere(self, env):
        from starlette.requests import Request

        for value in ("//evil.example", "https://evil.example", "../logout", "a/b"):
            request = Request({"type": "http", "headers": [
                (b"cookie", f"mindrouter_device_link={value}".encode())]})
            assert env.routes._resume_device_link(request) is None

    async def test_an_unknown_request_is_a_404_page(self, env):
        _sign_in(env)
        res = await env.browser.get("/dashboard/device-link/nope")
        assert res.status_code == 404 and "does not exist" in res.text

    async def test_an_expired_request_cannot_be_approved(self, env):
        link = await _request(env)
        await _age(env, link)
        page = await _approve(env, link)
        assert "expired" in page.text.lower()
        assert (await _claim(env, link)).status_code == 409
