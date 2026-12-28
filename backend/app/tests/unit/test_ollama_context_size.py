"""A failed /api/show must not change the context size a model is loaded at.

Newer Ollama lists each model's maximum context in /api/tags. Discovery used
to save that number whenever /api/show failed, and the gateway sends the saved
number as num_ctx, so one failed call reloaded a 32k model at 128k.
"""

from contextlib import asynccontextmanager

import httpx
import pytest

from backend.app.core.telemetry.adapters.ollama import OllamaAdapter

URL = "http://ollama.test"


def _adapter(listed=None, show=None):
    """An adapter for a server with one model. ``show=None``: /api/show fails."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            details = {} if listed is None else {"context_length": listed}
            return httpx.Response(200, json={"models": [{"name": "m:1b", "details": details}]})
        if request.url.path == "/api/show" and show is not None:
            return httpx.Response(200, json=show)
        return httpx.Response(500)

    adapter = OllamaAdapter(URL)
    adapter._client = httpx.AsyncClient(base_url=URL, transport=httpx.MockTransport(handler))
    return adapter


def _show(max_ctx, num_ctx=None):
    return {
        "parameters": f"num_ctx {num_ctx}" if num_ctx else "",
        "model_info": {"general.architecture": "a", "a.context_length": max_ctx},
    }


@pytest.mark.parametrize(
    "listed, fallback",
    [(131072, 32768), (8192, 8192), (None, 32768), (0, 32768), ("131072", 32768)],
)
async def test_failed_show_leaves_the_context_unknown(listed, fallback):
    (model,) = (await _adapter(listed).discover_capabilities()).models
    assert model.context_length is None
    assert model.fallback_context_length == fallback


@pytest.mark.parametrize(
    "show, expected",
    [
        (_show(131072), 32768),
        (_show(8192), 8192),
        (_show(131072, num_ctx=65536), 65536),  # a Modelfile may ask for more
        ({"model_info": {}}, None),
    ],
)
async def test_context_comes_from_show(show, expected):
    (model,) = (await _adapter(131072, show).discover_capabilities()).models
    assert model.context_length == expected


@pytest.fixture
async def discover(monkeypatch):
    """Run the registry's own discovery and return the saved model row."""
    pytest.importorskip("aiosqlite")
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.core.telemetry import registry as registry_module
    from backend.app.db.models import Backend, BackendEngine, Base, Model

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    tables = [Base.metadata.tables[t] for t in ("nodes", "backends", "models")]
    async with engine.begin() as conn:
        await conn.run_sync(lambda s: Base.metadata.create_all(s, tables=tables))
    session = async_sessionmaker(engine, expire_on_commit=False)

    @asynccontextmanager
    async def db_context():
        async with session() as db:
            yield db
            await db.commit()

    monkeypatch.setattr(registry_module, "get_async_db_context", db_context)
    async with db_context() as db:
        db.add(Backend(id=1, name="b", url=URL, engine=BackendEngine.OLLAMA))
    registry = registry_module.BackendRegistry()

    async def run(listed=None, show=None, **saved):
        if saved:  # change the saved row first
            async with db_context() as db:
                row = (await db.execute(select(Model))).scalar_one()
                for column, value in saved.items():
                    setattr(row, column, value)
        registry._adapters[1] = _adapter(listed, show)
        await registry._discover_backend(1)
        async with session() as db:
            return (await db.execute(select(Model))).scalar_one()

    yield run
    await engine.dispose()


@pytest.mark.parametrize("num_ctx, saved", [(None, 32768), (8192, 8192), (65536, 65536)])
async def test_saved_context_survives_a_failed_show(discover, num_ctx, saved):
    show = _show(131072, num_ctx)
    assert (await discover(131072, show)).context_length == saved
    row = await discover(131072)
    assert row.context_length == saved
    assert row.model_max_context == 131072
    assert (await discover(131072, show)).context_length == saved


@pytest.mark.parametrize("listed", [131072, None])  # older Ollama lists no maximum
async def test_new_model_gets_the_cap_until_show_works(discover, listed):
    assert (await discover(listed)).context_length == 32768
    assert (await discover(listed, _show(131072, num_ctx=8192))).context_length == 8192


async def test_new_small_model_gets_its_own_maximum(discover):
    assert (await discover(8192)).context_length == 8192


async def test_empty_saved_context_is_filled(discover):
    # An older release saved nothing when /api/show failed for a new model.
    await discover(131072, _show(131072))
    assert (await discover(131072, context_length=None)).context_length == 32768


async def test_admin_override_still_wins(discover):
    assert (await discover(131072, _show(131072))).context_length == 32768
    assert (await discover(131072, context_length_override=16384)).context_length == 16384
    assert (await discover(131072, _show(131072))).context_length == 16384
