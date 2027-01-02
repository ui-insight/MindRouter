############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_app_sessions_at_once.py: two sessions of one person, started
#     by a registered app at the same moment
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""A session that loses the race for an account must still be answered.

These tests run the endpoint: a rollback expires everything the request had
loaded, which no look at the source shows. The same with sessions that really
run at the same time: tests/integration/test_app_sessions_mariadb.py.
"""

import pytest
from fastapi import HTTPException
from sqlalchemy import BigInteger, Integer, MetaData, select
from sqlalchemy.exc import DataError, IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from starlette.requests import Request

from backend.app.api import apps_api
from backend.app.db.base import Base
from backend.app.db.models import ApiKey, App, Group
from backend.app.security.entra_tokens import EntraIdentity

TABLES = ("groups", "users", "quotas", "app_config", "admin_audit_log", "apps", "api_keys")


@pytest.fixture
async def start_session(monkeypatch):
    """Start a session as a registered app would, against a small database."""
    tables = MetaData()
    for name in TABLES:
        for column in Base.metadata.tables[name].to_metadata(tables).primary_key.columns:
            if isinstance(column.type, BigInteger):
                column.type = Integer()  # SQLite numbers only INTEGER keys by itself
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(tables.create_all)
    sessions = async_sessionmaker(engine, expire_on_commit=False)

    async def verified(token, **_):
        return EntraIdentity(oid="oid-1", tid="tenant", email="p@example.edu", display_name="P", raw_claims={})

    monkeypatch.setattr(apps_api, "verify_entra_id_token", verified)
    async with sessions() as db:
        db.add(Group(name="other", display_name="Other", token_budget=0))
        app = App(slug="demo", name="Demo", status="active", entra_client_id="client", entra_tenant_id="tenant")
        db.add(app)
        await db.commit()

        async def start():
            return await apps_api.create_app_session(
                "demo", apps_api.AppSessionRequest(id_token="t"),
                Request({"type": "http", "headers": [], "client": ("192.0.2.1", 1)}),
                db, (None, ApiKey(id=1, app_id=app.id)),
            )

        start.sessions = sessions
        yield start
    await engine.dispose()


def database_error(kind, code):
    return kind("INSERT", {}, Exception(code, "text from the database"))


def fail_first(monkeypatch, error, times=1, meanwhile=None):
    """Let the first ``times`` attempts end with ``error``. Returns the list of
    all attempts; ``meanwhile`` runs during the first one."""
    real, attempts = apps_api._provision_user, []

    async def provision(db, identity):
        attempts.append(identity.oid)
        if len(attempts) <= times:
            if meanwhile and len(attempts) == 1:
                await meanwhile(real, identity)
            raise error
        return await real(db, identity)

    monkeypatch.setattr(apps_api, "_provision_user", provision)
    return attempts


@pytest.mark.parametrize("kind, code", [
    (IntegrityError, 1062),     # the other session created the account
    (OperationalError, 1020),   # it changed the account
    (OperationalError, 1213),   # deadlock
])
async def test_the_session_that_lost_gets_the_account_of_the_other(start_session, monkeypatch, kind, code):
    made = []

    async def other_session(real, identity):
        async with start_session.sessions() as db:
            user, created = await real(db, identity)
            assert created
            made.append(user.id)
            await db.commit()

    attempts = fail_first(monkeypatch, database_error(kind, code), meanwhile=other_session)
    answer = await start_session()
    assert len(attempts) == 2
    assert answer.user_id == made[0]
    assert answer.api_key and answer.rotated


@pytest.mark.parametrize("gone", [False, True], ids=["disabled", "removed"])
async def test_an_app_switched_off_while_a_session_waited_gets_no_key(start_session, monkeypatch, gone):
    async def administrator(real, identity):
        async with start_session.sessions() as db:
            app = (await db.execute(select(App))).scalar_one()
            if gone:
                await db.delete(app)
            else:
                app.status = "disabled"
            await db.commit()

    fail_first(monkeypatch, database_error(OperationalError, 1020), meanwhile=administrator)
    with pytest.raises(HTTPException) as refused:
        await start_session()
    assert refused.value.status_code == 404
    async with start_session.sessions() as db:
        assert (await db.execute(select(ApiKey.id))).first() is None


async def test_it_does_not_try_forever(start_session, monkeypatch):
    attempts = fail_first(monkeypatch, database_error(OperationalError, 1213), times=99)
    with pytest.raises(OperationalError):
        await start_session()
    assert len(attempts) == apps_api.MAX_PROVISION_ATTEMPTS


@pytest.mark.parametrize("kind, code", [
    (DataError, 1406),
    (OperationalError, 1205),   # a lock wait that ran out: the app has waited long enough
    (OperationalError, 2006),
])
async def test_other_database_errors_are_not_retried(start_session, monkeypatch, kind, code):
    attempts = fail_first(monkeypatch, database_error(kind, code))
    with pytest.raises(kind):
        await start_session()
    assert len(attempts) == 1
