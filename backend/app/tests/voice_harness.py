############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# voice_harness.py: the real /v1/audio routes in a bare FastAPI
#     app, for tests (no database, no auth, no registry).
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Serve the real voice router with only its collaborators replaced.

Form parsing, validation, the upstream call and the response path are the
production code. Auth, quota, the audit write, app_config and backend
selection are stand-ins; ``recorded`` collects what would have been audited.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from fastapi import FastAPI

STT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"


def make_voice_app(monkeypatch, stt_url="http://stt.test", upstream_transport=None):
    """(app, recorded). ``upstream_transport`` replaces the network for the
    upstream call only; None dials ``stt_url`` for real."""
    from backend.app.api import voice_api
    from backend.app.services import voice_router

    config = {"voice.stt_enabled": True, "voice.stt_model": STT_MODEL, "voice_api.stt_quota_tokens": 200}
    recorded = []

    async def get_config_json(db, key, default=None):
        return config.get(key, default)

    async def record(db, user, api_key, request, **kwargs):
        recorded.append(kwargs)

    async def resolve(db, kind):
        return SimpleNamespace(url=stt_url, api_key=None, backend_id=54, backend_name="stt-test")

    monkeypatch.setattr(voice_api.crud, "get_config_json", get_config_json)
    monkeypatch.setattr(voice_api, "_check_quota", AsyncMock())
    monkeypatch.setattr(voice_api, "_record_and_complete", record)
    monkeypatch.setattr(voice_router, "resolve_voice_backend", resolve)
    if upstream_transport is not None:
        # Only this module's view of httpx, so the test's own client is untouched.
        monkeypatch.setattr(voice_api, "httpx", SimpleNamespace(
            AsyncClient=lambda **kw: httpx.AsyncClient(transport=upstream_transport, **kw),
            TimeoutException=httpx.TimeoutException, HTTPError=httpx.HTTPError))

    app = FastAPI()
    app.include_router(voice_api.router)
    app.dependency_overrides[voice_api.get_async_db] = lambda: AsyncMock()
    app.dependency_overrides[voice_api.authenticate_request] = lambda: (SimpleNamespace(id=1), SimpleNamespace(id=2))
    return app, recorded


def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mindrouter.test", timeout=700)
