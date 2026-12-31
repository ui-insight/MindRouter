############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_model_types.py: /v1/models says what kind of model each
#     entry is, and lists the other kinds when asked
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The real endpoints with a made-up registry and settings."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from backend.app.api import anthropic_api, models_api
from backend.app.api.model_availability import KINDS
from backend.app.core import rpm_limits
from backend.app.db import crud
from backend.app.db.models import Backend, BackendEngine, BackendStatus, Modality

ON = {"voice.tts_enabled": True, "voice.stt_enabled": True, "mesh.enabled": True, "decisions.enabled": True,
      "extract.enabled": True, "mesh.license_acceptance": {"hunyuan3d21": {"accepted_by": "admin"}}}
UPSTREAMS = {
    "decisions.upstreams": {"clef": {"url": "http://decision-78.test", "api_key": "secret-1", "images": True}},
    "extract.upstreams": {"clairic": {"url": "http://extract-21.test", "api_key": "secret-2"}},
}


def _backend(backend_id, engine, status="healthy"):
    return Backend(id=backend_id, name=f"{engine}-{backend_id}", url=f"http://{engine}-{backend_id}.test",
                   engine=BackendEngine(engine), status=BackendStatus(status))


def _row(name, modality):
    return SimpleNamespace(
        name=name, modality=modality, supports_multimodal=False, supports_thinking=False, supports_tools=False,
        context_length=None, model_max_context=None, parameter_count=None, quantization=None, family=None,
        created_at=None)


@pytest.fixture
def site(monkeypatch):
    site = SimpleNamespace(
        config={**ON, **UPSTREAMS}, aliases={"default-llm": "qwen", "my-voice": "kokoro", "my-dec": "clef"},
        servers={
            1: (_backend(1, "vllm"), [("qwen", Modality.MULTIMODAL), ("old", None), ("bge-embed", Modality.EMBEDDING),
                                      ("bge-rank", Modality.RERANKING)]),
            2: (_backend(2, "diffusion"), [("flux", Modality.IMAGE_GENERATION)]),
            3: (_backend(3, "video"), [("ltx", Modality.VIDEO_GENERATION)]),
            4: (_backend(4, "mesh"), [("tencent/Hunyuan3D-2.1", Modality.MESH_GENERATION)]),
            55: (_backend(55, "tts"), [("kokoro", Modality.TTS)]),
            54: (_backend(54, "stt"), [("whisper", Modality.STT)]),
            78: (_backend(78, "decision"), []),
            21: (_backend(21, "extract"), []),
        })

    async def all_backends():
        return [b for b, _ in site.servers.values()]

    async def healthy():
        return [b for b, _ in site.servers.values() if b.status == BackendStatus.HEALTHY]

    async def rows(backend_id):
        return [_row(*m) for m in site.servers[backend_id][1]]

    registry = SimpleNamespace(
        get_all_backends=all_backends, get_healthy_backends=healthy, get_backend_models=rows,
        get_alias_cache=lambda: site.aliases, resolve_alias=lambda m: (site.aliases.get(m, m), None))

    async def config(db, key, default=None):
        return site.config.get(key, default)

    monkeypatch.setattr(crud, "get_config_json", config)
    monkeypatch.setattr(models_api, "get_registry", lambda: registry)
    monkeypatch.setattr(rpm_limits, "get_registry", lambda: registry, raising=False)
    from backend.app.services import inference
    monkeypatch.setattr(inference, "_get_sampling_policies", AsyncMock(return_value={}))
    app = FastAPI()
    app.include_router(models_api.router)
    app.include_router(anthropic_api.router)
    app.dependency_overrides[models_api.get_async_db] = lambda: None
    app.dependency_overrides[models_api.authenticate_request] = lambda: (None, None)

    async def ask(query="", path="/v1/models"):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            r = await client.get(path + query)
        site.text = r.text
        return {m["id"]: m for m in r.json()["data"]} if r.status_code == 200 else r

    site.ask = ask
    return site


async def test_the_default_list_is_text_only_and_says_the_types(site):
    """Chat programs offer everything in it as a chat model."""
    models = await site.ask()
    assert {name: m["type"] for name, m in models.items()} == {
        "qwen": "chat", "old": "chat", "default-llm": "chat", "bge-embed": "embedding", "bge-rank": "reranking"}
    assert {m["endpoint"] for m in models.values()} == {"/v1/chat/completions", "/v1/embeddings", "/v1/rerank"}
    assert await site.ask("?type=text") == models


async def test_all_lists_every_kind_with_its_endpoint(site):
    models = await site.ask("?type=all")
    assert {name: (m["type"], m["endpoint"]) for name, m in models.items() if m["type"] not in models_api.TEXT_TYPES} == {
        "kokoro": ("tts", "/v1/audio/speech"), "my-voice": ("tts", "/v1/audio/speech"),
        "whisper": ("stt", "/v1/audio/transcriptions"), "flux": ("image", "/v1/images/generations"),
        "ltx": ("video", "/v1/videos"), "tencent/Hunyuan3D-2.1": ("mesh", "/v1/meshes"),
        "clef": ("decision", "/v1/systemone"), "clairic": ("extract", "/v1/systemone/extract")}
    assert models["clef"]["backends"] == ["decision-78"] and models["kokoro"]["backends"] == ["tts-55"]
    # No claim they cannot keep: a chat client reads these.
    for name in ("kokoro", "whisper", "flux", "clairic"):
        assert not any(models[name]["capabilities"].values()) and models[name]["reasoning"] is None
        assert models[name]["sampling"] is None
    assert [k for k, v in models["clef"]["capabilities"].items() if v] == ["multimodal"]
    assert "secret" not in site.text and ".test" not in site.text        # neither keys nor addresses


async def test_an_embedding_model_without_embed_in_its_name(site):
    """Ollama says what "bge-m3" is; the type and the capability must agree."""
    site.servers[1][1].append(("bge-m3", Modality.EMBEDDING))
    models = await site.ask()
    assert {n for n, m in models.items() if m["type"] == "embedding"} == {"bge-embed", "bge-m3"}
    assert {n for n, m in models.items() if m["capabilities"]["embeddings"]} == {"bge-embed", "bge-m3"}


@pytest.mark.parametrize("kind,names", [
    ("tts", {"kokoro", "my-voice"}), ("decision", {"clef"}), ("CHAT", {"qwen", "old", "default-llm"}), ("mesh", {"tencent/Hunyuan3D-2.1"})])
async def test_one_kind(site, kind, names):
    assert set(await site.ask(f"?type={kind}")) == names


async def test_an_unknown_kind_is_a_400_that_names_them(site):
    r = await site.ask("?type=audio")
    assert r.status_code == 400 and "text, all, chat, embedding" in r.json()["detail"]["error"]["message"]


@pytest.mark.parametrize("key,gone", [
    ("voice.tts_enabled", {"kokoro", "my-voice"}), ("voice.stt_enabled", {"whisper"}), ("img.enabled", {"flux"}),
    ("vid.enabled", {"ltx"}), ("mesh.enabled", {"tencent/Hunyuan3D-2.1"}), ("decisions.enabled", {"clef"}),
    ("extract.enabled", {"clairic"})])
async def test_what_is_switched_off_is_not_listed(site, key, gone):
    before = set(await site.ask("?type=all"))
    site.config[key] = False
    assert before - set(await site.ask("?type=all")) == gone


@pytest.mark.parametrize("backend_id,gone", [(78, "clef"), (21, "clairic"), (54, "whisper"), (55, "kokoro")])
async def test_a_model_whose_servers_are_down_is_not_listed(site, backend_id, gone):
    site.servers[backend_id][0].status = BackendStatus.UNHEALTHY
    models = await site.ask("?type=all")
    assert gone not in models and len(models) >= 10


async def test_speech_set_by_its_url_alone_is_listed(site):
    del site.servers[55], site.servers[54]
    site.config.update({"voice.tts_url": "http://plain.test", "voice.stt_url": "http://plain.test", "voice.stt_model": "w3"})
    models = await site.ask("?type=all")
    assert {n for n, m in models.items() if m["type"] in ("tts", "stt")} == {"kokoro", "my-voice", "tts-1", "tts-1-hd", "w3"}
    assert models["w3"]["backends"] == [] and ".test" not in site.text


async def test_a_speech_server_that_reports_nothing_has_the_configured_model(site):
    """One that reports other names probably does not."""
    assert "whisper-large-v3-turbo" not in await site.ask("?type=stt")
    site.servers[54] = (site.servers[54][0], [])
    assert set(await site.ask("?type=stt")) == {"whisper-large-v3-turbo"}


async def test_speech_through_an_unregistered_url_is_listed_next_to_registered_servers(site):
    """It answers when they cannot."""
    site.config["voice.tts_url"] = "http://spare.test"
    site.servers[55][0].status = BackendStatus.UNHEALTHY
    assert set(await site.ask("?type=tts")) == {"kokoro", "tts-1", "tts-1-hd", "my-voice"}
    site.config["voice.tts_url"] = "http://TTS-55.test/"        # the server that is down
    assert await site.ask("?type=tts") == {}
    site.config["voice.stt_url"] = "http://spare.test"
    assert set(await site.ask("?type=stt")) == {"whisper", "whisper-large-v3-turbo"}


async def test_a_3d_model_that_waits_for_its_license_is_not_listed(site):
    del site.config["mesh.license_acceptance"]
    assert await site.ask("?type=mesh") == {}


async def test_the_anthropic_list_keeps_its_own_meaning_of_type(site):
    models = await site.ask("?type=all", path="/anthropic/v1/models")
    assert set(models) == {"qwen", "old", "default-llm", "bge-embed", "bge-rank"}
    assert {m["type"] for m in models.values()} == {"model"}


def test_every_modality_has_a_type_and_an_endpoint():
    assert set(models_api.TYPES) == {m.value for m in Modality} == set(KINDS)
    assert set(models_api._ENDPOINTS) == set(models_api.TYPES.values())
    assert set(models_api._SWITCHES) == set(models_api.TYPES.values()) - set(models_api.TEXT_TYPES)
