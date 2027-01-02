############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_app_sessions_mariadb.py: sessions of a registered app that
#     really start at the same moment, against a real MariaDB
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Skipped unless ``MINDROUTER_TEST_MARIADB_URL`` names a server where the user
may create databases:

    MINDROUTER_TEST_MARIADB_URL=mysql+aiomysql://root:test@127.0.0.1:3390/ \\
        pytest backend/app/tests/integration/test_app_sessions_mariadb.py

The test makes a database of its own and drops it at the end.
"""

import asyncio
import os
import uuid
from datetime import datetime

import pytest
from sqlalchemy import MetaData, event, func, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.requests import Request

from backend.app.api import apps_api
from backend.app.db.base import Base
from backend.app.db.models import ApiKey, App, Group, Quota, User
from backend.app.security.entra_tokens import EntraIdentity

_URL = os.environ.get("MINDROUTER_TEST_MARIADB_URL")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _URL, reason="MINDROUTER_TEST_MARIADB_URL not set (needs a real MariaDB)"),
]

TABLES = ("groups", "users", "quotas", "app_config", "admin_audit_log", "apps", "api_keys")


@pytest.fixture(params=["ON", "OFF"], ids=lambda v: f"snapshot_isolation_{v}")
async def sessions(request):
    """A database with one app. MariaDB from 11.6.2 on refuses to change a row
    that changed since the transaction began; older ones overwrite it."""
    name = "app_sessions_" + uuid.uuid4().hex[:8]
    server = create_async_engine(make_url(_URL), isolation_level="AUTOCOMMIT")
    async with server.connect() as conn:
        if not (await conn.execute(text("SHOW VARIABLES LIKE 'innodb_snapshot_isolation'"))).first():
            await server.dispose()
            pytest.skip("this MariaDB has no innodb_snapshot_isolation")
        await conn.execute(text(f"CREATE DATABASE {name} CHARACTER SET utf8mb4"))
    engine = create_async_engine(make_url(_URL).set(database=name), pool_size=20)

    @event.listens_for(engine.sync_engine, "connect")
    def set_isolation(connection, _):
        cursor = connection.cursor()
        cursor.execute(f"SET SESSION innodb_snapshot_isolation={request.param}")
        cursor.close()

    try:
        tables = MetaData()
        for table in TABLES:
            Base.metadata.tables[table].to_metadata(tables)
        async with engine.begin() as conn:
            await conn.run_sync(tables.create_all)
        make = async_sessionmaker(engine, expire_on_commit=False)
        async with make() as db:
            db.add(Group(name="other", display_name="Other", token_budget=0))
            db.add(App(slug="demo", name="Demo", status="active", entra_client_id="client", entra_tenant_id="tenant"))
            await db.commit()
        yield make
    finally:
        await engine.dispose()
        async with server.connect() as conn:
            await conn.execute(text(f"DROP DATABASE {name}"))
        await server.dispose()


def identity_of(person):
    return EntraIdentity(oid=f"oid-{person}", tid="tenant", email=f"{person}@example.edu", display_name=person, raw_claims={})


@pytest.fixture(autouse=True)
def entra(monkeypatch):
    async def verified(token, **_):
        return identity_of(token)

    monkeypatch.setattr(apps_api, "verify_entra_id_token", verified)


async def test_a_session_that_starts_over_blocks_nobody(sessions, monkeypatch):
    """Looking for an account that does not exist yet, with a lock, would keep
    everybody else from creating it."""
    real, attempts = apps_api._provision_user, []

    async def provision(db, identity):
        attempts.append(identity)
        if len(attempts) == 1:
            raise OperationalError("INSERT", {}, Exception(1213, "Deadlock found"))
        async with sessions() as other:
            await other.execute(text("SET SESSION innodb_lock_wait_timeout = 1"))
            user, _ = await real(other, identity)
            await other.commit()
        return user, True

    monkeypatch.setattr(apps_api, "_provision_user", provision)
    async with sessions() as db:
        user, _ = await apps_api._provision_in_turn(db, "demo", identity_of("dora"))
    assert user.azure_oid == "oid-dora" and len(attempts) == 2


async def test_sessions_that_start_together_are_all_answered(sessions):
    async def start(person, ready, count):
        async with sessions() as db:
            # Everybody has begun a transaction before anybody goes on.
            app_id = (await db.execute(select(App.id))).scalar_one()
            ready.append(person)
            while len(ready) < count:
                await asyncio.sleep(0.001)
            return await apps_api.create_app_session(
                "demo", apps_api.AppSessionRequest(id_token=person),
                Request({"type": "http", "headers": [], "client": ("192.0.2.1", 1)}),
                db, (None, ApiKey(id=1, app_id=app_id)),
            )

    async def together(person, count):
        ready = []
        return await asyncio.gather(*(start(person, ready, count) for _ in range(count)))

    for person, count in (("ada", 2), ("ben", 2), ("cleo", 8)):
        new = await together(person, count)
        # Now the account exists. Its last sign-in must lie in the past: the
        # column has whole seconds, and writing the same value is no change.
        async with sessions() as db:
            await db.execute(update(User).values(last_login_at=datetime(2020, 1, 1)))
            await db.commit()
        again = await together(person, count)
        assert len({a.user_id for a in new + again}) == 1
        assert any(a.api_key for a in new)

    async with sessions() as db:
        assert (await db.execute(select(func.count(User.id)))).scalar_one() == 3
        assert (await db.execute(select(func.count(Quota.id)))).scalar_one() == 3
