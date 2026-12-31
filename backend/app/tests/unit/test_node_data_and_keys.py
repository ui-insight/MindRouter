"""What nodes report stays harmless, and their keys stay secret (2.9.143).

Three places around the sidecar client (test_sidecar_client.py has the client
itself): the pages that show what a node reports, the audit log and database
errors, which must not contain a node's key, and the reload with which a worker
picks up a new key or address that another worker saved.
"""

import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.app.api import admin_api
from backend.app.core.telemetry import registry as registry_mod
from backend.app.dashboard import routes
from backend.app.db import crud, session as session_mod
from backend.app.db.models import AdminAuditLog, BackendEngine, NodeStatus

_TEMPLATES = Path(__file__).resolve().parents[2] / "dashboard" / "templates" / "admin"
KEY = "the-key-of-this-node"


# -- the pages ----------------------------------------------------------------

_TEXT = re.compile(
    r"\.(name|hostname|driver_version|cuda_version|compute_capability|uuid|version|url|engine|node_name|gpu_indices|model)\b"
    r"|^(m|gpuType|computeCap|cudaVer|gpuIndices)$"
)


@pytest.mark.parametrize("page", ["metrics.html", "energy.html"])
def test_text_in_the_live_pages_is_escaped(page):
    html = (_TEMPLATES / page).read_text()
    inserted = re.findall(r"\$\{([^{}]*)\}", html) + re.findall(r"<td>' \+ ([^+]*) \+", html)
    text_values = [e for e in inserted if _TEXT.search(e.strip())]
    assert text_values
    assert [e for e in text_values if "escapeHtml(" not in e] == []
    for character in "&<>\"'":
        assert f"'{character}': '&" in html or f'"{character}": \'&' in html


# -- the audit log and database errors ----------------------------------------


@pytest.fixture
async def audit(monkeypatch):
    """The real audit table, and a registry that accepts every change."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(AdminAuditLog.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as db:
        # SQLite only numbers INTEGER keys by itself, not BIGINT ones.
        numbers = iter(range(1, 100))
        monkeypatch.setattr(db, "add", lambda row, add=db.add: (setattr(row, "id", next(numbers)), add(row)))

        @asynccontextmanager
        async def context():
            yield db

        node = NS(id=3, name="gpu-1", hostname=None, sidecar_url="https://gpu-1:8007", sidecar_key=KEY, server_key=None,
                  status=NodeStatus.ONLINE, gpu_count=1, driver_version=None, cuda_version=None, sidecar_version=None)
        registry = NS(update_node=AsyncMock(return_value=node))
        for module in (admin_api, routes):
            monkeypatch.setattr(module, "get_async_db_context", context)
            monkeypatch.setattr(module, "get_registry", lambda: registry)
        monkeypatch.setattr(admin_api, "_get_client_ip", lambda request: "10.0.0.9")
        monkeypatch.setattr(routes, "get_client_ip", lambda request: "10.0.0.9")
        monkeypatch.setattr(crud, "get_node_by_id", AsyncMock(return_value=node))

        async def entry():
            row = (await db.execute(select(AdminAuditLog).order_by(AdminAuditLog.id.desc()))).scalars().first()
            raw = (await db.execute(text("SELECT group_concat(after_value) FROM admin_audit_log"))).scalar()
            assert KEY not in raw
            return row.after_value

        yield NS(entry=entry, registry=registry, db=db)
    await engine.dispose()


async def test_a_new_key_is_saved_but_not_in_the_audit_log(audit):
    async def patch(**fields):
        await admin_api.update_node(3, None, admin_api.NodeUpdateRequest(**fields), admin=NS(id=1), db=audit.db)

    await patch(sidecar_key=KEY, hostname="gpu-1.example.org")
    assert audit.registry.update_node.await_args.kwargs["sidecar_key"] == KEY
    assert await audit.entry() == {"sidecar_key": "[hidden]", "hostname": "gpu-1.example.org"}
    # Removing the key looks different from setting it.
    await patch(sidecar_key=None)
    assert await audit.entry() == {"sidecar_key": None}


async def test_the_nodes_page_records_that_the_key_changed(audit, monkeypatch):
    monkeypatch.setattr(routes, "get_session_user_id", lambda request: 1)
    monkeypatch.setattr(crud, "get_user_by_id", AsyncMock(return_value=NS(group=NS(is_admin=True))))
    for key, expected in ((f" {KEY} ", {"sidecar_key": "[hidden]"}), ("", {})):
        await routes.edit_node(None, 3, name="gpu-1", hostname="", sidecar_url="https://gpu-1:8007", sidecar_key=key, db=audit.db)
        assert await audit.entry() == {"name": "gpu-1", "hostname": None, "sidecar_url": "https://gpu-1:8007", **expected}


def test_only_the_text_of_credentials_is_hidden():
    value = {
        "sidecar_key": KEY, "search.brave.api_key": KEY, "smtp_password": KEY, "nested": [{"client_secret": KEY}],
        "api_key": "", "sidecar_key_set": True, "api_keys": 3, "key_prefix": "mr2_ab", "token_budget": 5, "name": "x",
    }
    assert crud._hide_secrets(value) == value | {
        "sidecar_key": "[hidden]", "search.brave.api_key": "[hidden]", "smtp_password": "[hidden]",
        "nested": [{"client_secret": "[hidden]"}],
    }
    assert value["sidecar_key"] == KEY  # the caller's own copy is not changed
    assert crud._hide_secrets(None) is None


async def test_a_database_error_does_not_show_the_values():
    """The Nodes page puts the error of a failed edit into the address."""
    for engine in (session_mod.engine, session_mod.async_engine.sync_engine):
        assert engine.hide_parameters is not session_mod.settings.database_echo
    source = Path(session_mod.__file__).read_text()
    assert source.count("create_engine(") + source.count("create_async_engine(") == source.count("hide_parameters=hide_values")

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", hide_parameters=True)
    async with engine.connect() as conn:
        with pytest.raises(DBAPIError) as error:
            await conn.execute(text("UPDATE nodes SET sidecar_key = :key"), {"key": KEY})
    assert KEY not in str(error.value)
    assert "UPDATE nodes" in str(error.value)
    await engine.dispose()


# -- the reload ---------------------------------------------------------------


@pytest.fixture
def worker(monkeypatch):
    """A worker that knows one server, and a database with a new key for it."""
    registry = registry_mod.BackendRegistry()
    database = NS(version=7, down=False, slow=0, key="new-key")

    @asynccontextmanager
    async def context():
        yield MagicMock(commit=AsyncMock())

    def node():
        return NS(id=1, sidecar_url="http://gpu-1:8007", sidecar_key=database.key, server_key=None)

    async def nodes(db):
        if database.down:
            raise OSError("connection lost")
        found = [node()]
        await asyncio.sleep(database.slow)
        return found

    async def update_node(db, node_id, sidecar_key):
        database.key = sidecar_key
        return node()

    monkeypatch.setattr(registry_mod, "get_async_db_context", context)
    monkeypatch.setattr(registry_mod, "crud", NS(
        get_registry_version=AsyncMock(side_effect=lambda db: database.version),
        get_all_backends=AsyncMock(return_value=[
            NS(id=11, url="http://gpu-1:8000", engine=BackendEngine.VLLM, node_id=1, gpu_indices=[0])]),
        get_all_nodes=nodes, update_node=update_node, get_node_by_id=AsyncMock(), bump_registry_version=AsyncMock(),
    ))
    monkeypatch.setattr(registry, "load_alias_cache", AsyncMock())
    monkeypatch.setattr(registry, "_poll_all_backends", AsyncMock())
    monkeypatch.setattr(registry, "_collect_node_telemetry", AsyncMock())
    old_adapter, old_sidecar = MagicMock(close=AsyncMock()), MagicMock(close=AsyncMock(), sidecar_key="old-key")
    registry._adapters, registry._sidecar_clients = {11: old_adapter}, {1: old_sidecar}
    registry._node_backends, registry._backend_gpu_indices = {1: {11}}, {11: [0]}
    registry._registry_version = 6

    async def rounds(count):
        """Run the poll loop for this many rounds."""
        sleeps = 0

        async def sleep(_seconds):
            nonlocal sleeps
            sleeps += 1
            if sleeps > count + 1:  # one more pause belongs to the start of the loop
                raise registry_mod.asyncio.CancelledError

        monkeypatch.setattr(registry_mod, "asyncio", NS(
            sleep=sleep, CancelledError=registry_mod.asyncio.CancelledError,
            gather=registry_mod.asyncio.gather, Semaphore=registry_mod.asyncio.Semaphore))
        await registry._poll_loop()

    return NS(registry=registry, database=database, rounds=rounds, old=(old_adapter, old_sidecar))


@pytest.mark.parametrize("way", ["_reload_registry", "force_online"])
async def test_a_failed_reload_keeps_the_servers(worker, way):
    worker.database.down = True
    worker.registry._force_offline = True
    with pytest.raises(OSError):
        await getattr(worker.registry, way)()
    assert worker.registry.is_force_offline
    assert worker.registry._adapters == {11: worker.old[0]}
    assert worker.registry._sidecar_clients == {1: worker.old[1]}
    assert worker.registry._node_backends == {1: {11}}
    for client in worker.old:
        client.close.assert_not_awaited()


async def test_the_next_round_tries_a_failed_reload_again(worker):
    worker.database.down = True
    await worker.rounds(1)
    assert worker.registry._registry_version == 6
    assert worker.registry._sidecar_clients[1].sidecar_key == "old-key"

    worker.database.down = False
    await worker.rounds(1)
    assert worker.registry._registry_version == 7
    assert worker.registry._sidecar_clients[1].sidecar_key == "new-key"
    assert worker.registry._node_backends == {1: {11}}
    assert worker.registry._backend_gpu_indices == {11: [0]}
    for client in worker.old:
        client.close.assert_awaited_once()


async def test_a_change_during_a_reload_is_not_lost(worker):
    """The reload has read the old key when this worker saves a newer one."""
    worker.database.slow = 0.05
    reload = asyncio.create_task(worker.registry._reload_registry())
    await asyncio.sleep(0.01)
    await worker.registry.update_node(1, sidecar_key="newest-key")
    await reload
    assert worker.registry._sidecar_clients[1].sidecar_key == "newest-key"
