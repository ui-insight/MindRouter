############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_model_kinds.py: speech, image and other models next to
#     chat models: the backend form, and who may use which model
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Before 2.9.139 a chat request naming a speech model was sent to the speech
server, and saving a speech server on Admin > Backends made it an Ollama
server, because the form did not list its engine."""

import re
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from jinja2 import Environment
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from backend.app.api import model_availability as ma
from backend.app.core.telemetry import registry as registry_mod
from backend.app.db import crud
from backend.app.db.models import (
    ENGINE_LABELS,
    MODELLESS_ENGINES,
    SERVICE_MODALITIES,
    Backend,
    BackendEngine,
    BackendStatus,
    Modality,
    Model,
)

_APP = Path(__file__).resolve().parents[2]
CHAT, VOICE, EARS, PAINTER = "qwen/qwen3.8-27b", "kokoro", "whisper-large", "flux"


# -- Admin > Backends ---------------------------------------------------------


def _selects():
    """The engine <select> of the register form and of the edit form."""
    html = (_APP / "dashboard" / "templates" / "admin" / "backends.html").read_text()
    found = re.findall(r'<select[^>]*name="engine".*?</select>', html, re.S)
    assert len(found) == 2
    return found


def test_every_engine_has_a_label():
    assert set(ENGINE_LABELS) == set(BackendEngine) and all(ENGINE_LABELS.values())


@pytest.mark.parametrize("engine", list(BackendEngine))
def test_the_forms_offer_every_engine_and_the_edit_form_keeps_it(engine):
    register, edit = (
        Environment(autoescape=True).from_string(html).render(
            engine_labels=ENGINE_LABELS, item=SimpleNamespace(backend=SimpleNamespace(engine=engine)))
        for html in _selects()
    )
    for html in (register, edit):
        assert re.findall(r'<option value="([^"]+)"', html) == [e.value for e in ENGINE_LABELS]
    # What the browser sends when the form is saved without touching the engine.
    assert re.findall(r'<option value="([^"]+)" selected>', edit) == [engine.value]
    assert "selected" not in register


def test_the_page_gets_the_labels():
    source = (_APP / "dashboard" / "routes.py").read_text()
    page = source[source.index('"admin/backends.html"'):]
    assert '"engine_labels": ENGINE_LABELS' in page[:page.index("@dashboard_router")]


def test_the_metrics_page_lists_the_servers_that_are_not_language_models():
    html = (_APP / "dashboard" / "templates" / "admin" / "metrics.html").read_text()
    assert html.count("config-other-tbody") == 2
    assert "b.engine !== 'ollama' && b.engine !== 'vllm'" in html


# -- which model a request may use --------------------------------------------


@pytest.fixture
async def fleet(monkeypatch):
    """Real queries on an in-memory database: one server of each kind, healthy."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        for table in (Backend.__table__, Model.__table__):
            await conn.run_sync(lambda c, t=table: t.create(c))
    async with AsyncSession(engine, expire_on_commit=False) as db:
        rows = (
            (BackendEngine.VLLM, CHAT, Modality.CHAT), (BackendEngine.VLLM, "e5", Modality.EMBEDDING),
            (BackendEngine.TTS, VOICE, Modality.TTS), (BackendEngine.STT, EARS, Modality.STT),
            (BackendEngine.DIFFUSION, PAINTER, Modality.IMAGE_GENERATION),
        )
        for i, (kind, name, modality) in enumerate(rows, 1):
            db.add(Backend(id=i, name=f"server-{i}", url=f"http://10.0.0.{i}", engine=kind,
                           status=BackendStatus.HEALTHY, max_concurrent=4))
            db.add(Model(id=i, backend_id=i, name=name, modality=modality))
        await db.commit()

        @asynccontextmanager
        async def context():
            yield db

        monkeypatch.setattr(registry_mod, "get_async_db_context", context)
        monkeypatch.setattr(crud, "get_config_json", AsyncMock(side_effect=lambda _db, key, default=None: {
            "decisions.upstreams": {"clef": {"url": "http://10.0.1.1"}},
        }.get(key, default)))
        registry = object.__new__(registry_mod.BackendRegistry)
        yield SimpleNamespace(db=db, registry=registry)
    await engine.dispose()


async def _ask(fleet, name, modality=None):
    return await ma.model_availability(fleet.registry, name, modality)


async def test_a_text_request_reaches_only_text_models(fleet):
    assert await _ask(fleet, CHAT) == await _ask(fleet, "e5") == ma.AVAILABLE
    for name, kind in ((VOICE, "tts"), (EARS, "stt"), (PAINTER, "image_generation"), ("clef", "decision")):
        assert await crud.get_backends_with_model(fleet.db, name) == []
        assert await crud.get_model_backend_statuses(fleet.db, name) == set()
        assert not await crud.model_is_configured(fleet.db, name)
        assert await _ask(fleet, name) == kind
    assert await _ask(fleet, "no/such-model") == ma.UNKNOWN


async def test_an_image_request_reaches_only_image_models(fleet):
    assert await _ask(fleet, PAINTER, Modality.IMAGE_GENERATION) == ma.AVAILABLE
    assert await _ask(fleet, CHAT, Modality.IMAGE_GENERATION) == "chat"
    assert await _ask(fleet, VOICE, Modality.IMAGE_GENERATION) == "tts"


async def test_a_model_that_is_down_is_503_only_for_its_own_kind(fleet):
    for row in (await fleet.db.execute(Backend.__table__.select())).all():
        (await fleet.db.get(Backend, row.id)).status = BackendStatus.UNHEALTHY
    await fleet.db.commit()
    assert await _ask(fleet, CHAT) == ma.UNAVAILABLE
    assert await _ask(fleet, PAINTER, Modality.IMAGE_GENERATION) == ma.UNAVAILABLE
    assert await _ask(fleet, VOICE) == "tts"          # retrying will not help


async def test_one_name_of_two_kinds_goes_to_the_right_server(fleet):
    fleet.db.add(Model(id=99, backend_id=1, name=PAINTER, modality=Modality.CHAT))
    await fleet.db.commit()
    assert [b.id for b in await crud.get_backends_with_model(fleet.db, PAINTER)] == [1]
    assert [b.id for b in await crud.get_backends_with_model(fleet.db, PAINTER, Modality.IMAGE_GENERATION)] == [5]


def test_every_kind_has_a_name_and_an_endpoint():
    assert set(ma.KINDS) == {m.value for m in Modality}
    text = {Modality.CHAT, Modality.COMPLETION, Modality.EMBEDDING, Modality.MULTIMODAL, Modality.RERANKING}
    assert set(SERVICE_MODALITIES) == set(Modality) - text
    from backend.app.main import app
    paths = app.openapi()["paths"]
    for _what, endpoint in ma.KINDS.values():
        assert "post" in paths.get(endpoint, {}), endpoint


def test_the_answer_says_what_the_model_is_and_where_to_use_it():
    code, detail, headers = ma.openai_error(VOICE, "tts")
    assert (code, detail["error"]["code"], headers) == (404, "model_not_found", None)
    assert detail["error"]["message"] == (
        "The model 'kokoro' is a text-to-speech model and cannot be used here. Use it through /v1/audio/speech.")


async def test_a_failed_look_up_only_loses_the_better_message():
    registry = SimpleNamespace(
        model_exists=AsyncMock(return_value=False), model_is_configured=AsyncMock(return_value=False),
        model_kind=AsyncMock(side_effect=RuntimeError("database")))
    assert await ma.model_availability(registry, "m") == ma.UNKNOWN


def test_the_media_endpoints_ask_for_their_own_kind():
    for name, kind in (("v1_openai.py", "IMAGE"), ("video_api.py", "VIDEO"), ("mesh_api.py", "MESH")):
        assert f"model_availability(registry, model, Modality.{kind}_GENERATION)" in (_APP / "api" / name).read_text()


def test_a_waiting_chat_request_never_falls_back_to_other_servers():
    """It waited for its own model; any healthy server used to do."""
    source = (_APP / "services" / "inference.py").read_text()
    assert "get_healthy_backends()" not in source


def test_model_less_servers_stay_out_as_before():
    assert BackendEngine.DECISION in MODELLESS_ENGINES and BackendEngine.EXTRACT in MODELLESS_ENGINES


async def test_a_backend_with_a_new_engine_is_asked_for_its_models_again(monkeypatch):
    """The change deletes them, and nobody asked again until Refresh or a restart."""
    from contextlib import asynccontextmanager
    from backend.app.core.telemetry import registry as module

    row = SimpleNamespace(url="http://s.test", engine=BackendEngine.VLLM, node_id=None, gpu_indices=None)

    async def update(db, backend_id, **new):
        return SimpleNamespace(**{**vars(row), **{k: v for k, v in new.items() if k in vars(row)}})

    @asynccontextmanager
    async def session():
        yield None

    registry = module.BackendRegistry()
    monkeypatch.setattr(module, "get_async_db_context", session)
    monkeypatch.setattr(module.crud, "get_backend_by_id", AsyncMock(return_value=row))
    monkeypatch.setattr(module.crud, "update_backend", update)
    monkeypatch.setattr(registry, "_bump_registry_version", AsyncMock())
    registry._capabilities[7] = known = object()
    await registry.update_backend(7, url="http://s.test", engine=BackendEngine.VLLM, max_concurrent=9)
    assert registry._capabilities[7] is known               # the form sends every field each time
    await registry.update_backend(7, url="http://s.test", engine=BackendEngine.TTS)
    assert 7 not in registry._capabilities


# -- the column ---------------------------------------------------------------


def _migration_099():
    import importlib.util
    from pathlib import Path
    path = next((Path(__file__).resolve().parents[2] / "db/migrations/versions").glob("*_099_*.py"))
    spec = importlib.util.spec_from_file_location("migration_099", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_column_takes_every_kind_in_the_applications_order(monkeypatch):
    """An ENUM may only grow at its end: another order rewrites every row."""
    from backend.app.db.models import Modality
    migration, ran = _migration_099(), []
    monkeypatch.setattr(migration, "op", type("Op", (), {"execute": staticmethod(ran.append)}))
    assert (migration.revision, migration.down_revision) == ("099", "098")
    assert migration.MODALITY.replace("'", "").split(",") == [m.value for m in Modality]
    migration.upgrade()
    assert len(ran) == 2 and all("ALGORITHM=INSTANT, LOCK=NONE" in sql and "NOT NULL" in sql for sql in ran)
    assert "DEFAULT" not in ran[0] and "NOT NULL DEFAULT 'chat'" in ran[1]     # as the two columns were


def test_going_back_leaves_no_row_the_old_version_cannot_read(monkeypatch):
    migration, ran = _migration_099(), []
    monkeypatch.setattr(migration, "op", type("Op", (), {"execute": staticmethod(ran.append)}))
    migration.downgrade()
    assert [sql.split()[1] for sql in ran] == ["requests", "models"]
    assert all("SET modality = 'chat' WHERE modality IN ('decision', 'extract')" in sql for sql in ran)


async def test_a_persons_top_model_is_the_one_with_the_most_tokens():
    """Read-aloud is one free request per sentence: by number it always won."""
    from types import SimpleNamespace as Row
    from backend.app.db import crud
    asked = []

    class Db:
        async def execute(self, statement):
            asked.append(str(statement))
            rows = {1: [(5, 10000, 9000, 1000, 65)], 3: [(5, "qwen", 10000), (5, "kokoro", 0)]}.get(len(asked), [])
            user = Row(id=5, username="u", full_name="U", group=None, is_active=True, account_type="person")
            return Row(all=lambda: rows, scalars=lambda: Row(all=lambda: [user] if len(asked) == 2 else []))

    top, = await crud.get_top_active_users(Db())
    assert "sum(requests.total_tokens)" in asked[2] and "count(" not in asked[2]
    assert top["top_model"] == "qwen"
