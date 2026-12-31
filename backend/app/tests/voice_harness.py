############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# voice_harness.py: the speech API with stand-ins around it
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Serve the real voice router with only its collaborators replaced.

Form parsing, validation, services/speech.py, the scheduler, the upstream call
and the response path are the production code. Auth, the limits check, the
database, app_config, the registry and (usually) the network are stand-ins.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
from fastapi import FastAPI

STT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
TTS_NAMES = ("kokoro", "tts-1", "tts-1-hd")


def server(backend_id, engine, models, *, status="healthy", max_concurrent=2, url=None):
    """A registered speech server, as the scheduler and the look-up see it."""
    from backend.app.db.models import Backend, BackendEngine, BackendStatus

    row = Backend(
        id=backend_id, name=f"{engine}-{backend_id}", url=url or f"http://{engine}-{backend_id}.test",
        engine=BackendEngine(engine), status=BackendStatus(status), max_concurrent=max_concurrent,
        current_concurrent=0, priority=0, throughput_score=1.0, gpu_memory_gb=None,
    )
    return SimpleNamespace(row=row, models=list(models))


class _Httpx:
    """httpx as core/server_keys.py sees it, on another transport."""

    def __init__(self, transport):
        self._transport = transport

    def __getattr__(self, name):
        return getattr(httpx, name)

    def AsyncClient(self, **kwargs):
        return httpx.AsyncClient(transport=self._transport, **kwargs)


def make_voice_env(monkeypatch, *, upstream=None, servers=None, config=None):
    """The app with everything around it. ``upstream`` answers for the speech
    servers (an httpx transport or a handler); None dials them for real."""
    from backend.app.api import voice_api
    from backend.app.core import server_keys
    from backend.app.core.scheduler import policy, routing, upstream_dispatch
    from backend.app.dashboard import chat
    from backend.app.services import speech

    env = SimpleNamespace(rows=[], charged=[], cluster=[], config={
        "voice.stt_enabled": True, "voice.stt_model": STT_MODEL, "voice.tts_enabled": True,
        **(config or {}),
    }, speech=speech, voice_api=voice_api)
    env.servers = [server(55, "tts", TTS_NAMES), server(54, "stt", [STT_MODEL])] if servers is None else servers

    # -- database
    async def get_config_json(db, key, default=None):
        return env.config.get(key, default)

    async def get_servers_with_models(db, engine):
        return [(s.row.id, s.row.url, s.row.status, s.models) for s in env.servers if s.row.engine == engine]

    async def create_request(**kwargs):
        kwargs.pop("db")
        row = {**kwargs, "modality": kwargs["modality"].value, "status": "queued", "backend_id": None}
        env.rows.append(row)
        return SimpleNamespace(id=len(env.rows), request_uuid=f"uuid-{len(env.rows)}")

    async def started(db, row_id, backend_id):
        env.rows[row_id - 1].update(status="processing", backend_id=backend_id)

    async def completed(db, row_id, prompt_tokens=None, completion_tokens=None, tokens_estimated=False):
        env.rows[row_id - 1].update(status="completed", tokens=prompt_tokens + completion_tokens)

    async def failed(db, row_id, message, error_code=None):
        env.rows[row_id - 1].update(status="failed", error=message, code=error_code)

    async def charge(db, user_id, tokens):
        env.charged.append((user_id, tokens))

    crud = SimpleNamespace(
        get_config_json=get_config_json, get_servers_with_models=get_servers_with_models,
        create_request=create_request, update_request_started=started, update_request_completed=completed,
        update_request_failed=failed, update_quota_usage=charge, incr_quota_redis=AsyncMock(),
    )
    env.crud = crud

    @asynccontextmanager
    async def session():
        yield AsyncMock()

    async def load_backends(ids):
        return [s.row for s in env.servers if s.row.id in ids]

    # -- registry: every circuit closed, one alias
    env.open_circuits, env.failures, env.successes = set(), [], []
    registry = MagicMock()
    registry.resolve_alias = MagicMock(side_effect=lambda m: ({"my-voice": "kokoro"}.get(m, m), None))
    registry.is_backend_available = AsyncMock(side_effect=lambda bid: bid not in env.open_circuits)
    registry.report_live_failure = AsyncMock(side_effect=env.failures.append)
    registry.report_live_success = AsyncMock(side_effect=env.successes.append)
    registry.get_gpu_utilizations = AsyncMock(return_value={})
    registry.latency_tracker.get_all_latencies = AsyncMock(return_value={})
    registry.latency_tracker.record_latency = AsyncMock()
    registry.model_exists = AsyncMock(return_value=False)
    registry.model_is_configured = AsyncMock(return_value=False)
    registry.model_kind = AsyncMock(return_value=None)
    env.registry = registry

    # -- the real scheduler, counting slots in this process
    env.scheduler = policy.SchedulerPolicy()
    for name, value in (("_redis", None), ("_available", False), ("_adm_down_until", 0.0), ("_adm_snapshot", None)):
        monkeypatch.setattr(routing.redis_client, name, value)
    monkeypatch.setattr(policy, "get_scheduler", lambda: env.scheduler)
    monkeypatch.setattr(upstream_dispatch, "_load_backends", load_backends)
    monkeypatch.setattr(upstream_dispatch, "_user_weight", AsyncMock(return_value=("", 1.0)))

    user, key = SimpleNamespace(id=1, group=None), SimpleNamespace(id=2)
    for module in (speech, voice_api, chat):
        monkeypatch.setattr(module, "crud", crud)
    monkeypatch.setattr(speech, "get_registry", lambda: registry)
    monkeypatch.setattr(voice_api, "get_registry", lambda: registry)
    monkeypatch.setattr(speech, "get_async_db_context", session)
    monkeypatch.setattr(speech.redis_client, "incr_cluster_tokens", AsyncMock(
        side_effect=lambda *tokens: env.cluster.append(tokens)))
    env.quota_check = AsyncMock()
    monkeypatch.setattr(voice_api, "_check_quota", env.quota_check)
    for module in (voice_api, chat):
        monkeypatch.setattr(module, "real_model_name", lambda m: registry.resolve_alias(m)[0])
    env.chat_user = AsyncMock(return_value=(user, key))
    monkeypatch.setattr(chat, "_get_chat_user", env.chat_user)
    if upstream is not None:
        transport = upstream if isinstance(upstream, httpx.AsyncBaseTransport) else httpx.MockTransport(upstream)
        monkeypatch.setattr(server_keys, "httpx", _Httpx(transport))

    env.app = FastAPI()
    env.app.include_router(voice_api.router)
    env.app.include_router(chat.chat_router)
    env.app.dependency_overrides[voice_api.get_async_db] = lambda: AsyncMock()
    env.app.dependency_overrides[voice_api.authenticate_request] = lambda: (user, key)
    env.slots = lambda backend_id: env.scheduler.router._backend_queue_depths.get(backend_id, 0)
    return env


def make_voice_app(monkeypatch, stt_url=None, upstream_transport=None):
    """(app, rows) with one STT server: ``rows`` is what the request log holds."""
    servers = [server(54, "stt", [STT_MODEL], url=stt_url or "http://stt.test")]
    env = make_voice_env(monkeypatch, upstream=upstream_transport, servers=servers)
    return env.app, env.rows


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mindrouter.test", timeout=700)
