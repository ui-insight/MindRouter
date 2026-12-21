############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_backend_api_key.py: Per-backend outbound api_key
#     (migration 093) — the Bearer header the gateway sends
#     to external OpenAI-compatible providers, and the
#     X-Worker-Key override on the async video/mesh workers.
#
############################################################

"""Unit tests for the per-backend outbound api_key (migration 093).

Covers the three places the credential leaves the gateway:
  * the inference-proxy clients (services/inference.py),
  * the telemetry/discovery adapters (core/telemetry/adapters/*),
  * the async video/mesh worker clients (services/*_worker_client.py).

The adapters and worker clients are spec-loaded with the heavy package
chains stubbed (see test_dlp_backend_engine.py / test_mesh_worker_client.py);
inference.py is checked by source inspection because importing it pulls the
whole db/settings chain.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

_TESTS = Path(__file__).resolve().parents[2]
_ADAPT = _TESTS / "core" / "telemetry" / "adapters"
_SVC = _TESTS / "services"

_MISSING = object()
_settings = SimpleNamespace(
    internal_tls_verify=True,
    video_worker_fetch_max_mb=2048,
    mesh_worker_fetch_max_mb=512,
)
_STUBS = {
    "backend": MagicMock(),
    "backend.app": MagicMock(),
    "backend.app.services": MagicMock(),
    "backend.app.settings": MagicMock(get_settings=lambda: _settings),
    "backend.app.logging_config": MagicMock(get_logger=MagicMock(return_value=MagicMock())),
}


def _load(name, path, register=None):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[register] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Module loading at import time (mirrors test_mesh_runner.py / test_video_runner.py):
# the modules are spec-loaded ONCE while the package chain is stubbed, then
# sys.modules is restored. Loading inside a fixture instead would pick up
# whatever another test module left in sys.modules (the full-suite run showed
# exactly that pollution), so the load happens here, deterministically.
# ---------------------------------------------------------------------------

_IMPORT_PREV = {n: sys.modules.get(n, _MISSING) for n in list(_STUBS) + [
    "backend.app.core", "backend.app.core.telemetry",
    "backend.app.core.telemetry.models", "backend.app.core.pathsafe",
    "backend.app.services.video_worker_client",
]}
for _n, _s in _STUBS.items():
    sys.modules[_n] = _s
sys.modules.setdefault("backend.app.core", MagicMock())
sys.modules.setdefault("backend.app.core.telemetry", MagicMock())

# The real telemetry models + pathsafe (os/re-only), registered under the
# names the adapters / video_store import.
_TELEMETRY_MODELS = _load("telemetry_models_099", _TESTS / "core" / "telemetry" / "models.py", "backend.app.core.telemetry.models")
_PATHSAFE = _load("pathsafe_099", _TESTS / "core" / "pathsafe.py", "backend.app.core.pathsafe")

# The four adapters under test.
_ADAPTERS = {}
for _name in ("vllm", "ollama", "dlp", "decision"):
    _ADAPTERS[_name] = _load(f"{_name}_adapter_099", _ADAPT / f"{_name}.py")

# The two worker clients under test.
_VWC = _load("vwc_099", _SVC / "video_worker_client.py", "backend.app.services.video_worker_client")
_MWC = _load("mwc_099", _SVC / "mesh_worker_client.py")

for _n, _old in _IMPORT_PREV.items():
    if _old is _MISSING:
        sys.modules.pop(_n, None)
    else:
        sys.modules[_n] = _old


# ---------------------------------------------------------------------------
# Telemetry adapters: api_key -> Authorization: Bearer on every call
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def adapters():
    """The four adapter modules, spec-loaded at import time above."""
    return _ADAPTERS


class TestAdapterAuth:
    @pytest.mark.parametrize("name", ["vllm", "ollama", "dlp", "decision"])
    def test_key_becomes_bearer_header(self, adapters, name):
        mod = adapters[name]
        cls = getattr(mod, {
            "vllm": "VLLMAdapter",
            "ollama": "OllamaAdapter",
            "dlp": "DlpAdapter",
            "decision": "DecisionAdapter",
        }[name])
        a = cls("https://provider.example:8000", api_key="sk-test-123")
        assert a._auth_headers() == {"Authorization": "Bearer sk-test-123"}

    @pytest.mark.parametrize("name", ["vllm", "ollama", "dlp", "decision"])
    def test_no_key_means_no_header(self, adapters, name):
        mod = adapters[name]
        cls = getattr(mod, {
            "vllm": "VLLMAdapter",
            "ollama": "OllamaAdapter",
            "dlp": "DlpAdapter",
            "decision": "DecisionAdapter",
        }[name])
        a = cls("https://internal.example:8000")
        assert a._auth_headers() == {}
        assert a._client is None  # client is lazy; nothing was created

    @pytest.mark.parametrize("name", ["vllm", "ollama", "dlp", "decision"])
    def test_client_gets_header_at_construction(self, adapters, name):
        """The Bearer header must ride on the httpx client itself, so every
        health/discovery call carries it without per-call wiring."""
        mod = adapters[name]
        cls = getattr(mod, {
            "vllm": "VLLMAdapter",
            "ollama": "OllamaAdapter",
            "dlp": "DlpAdapter",
            "decision": "DecisionAdapter",
        }[name])
        a = cls("https://provider.example:8000", api_key="sk-test-123")
        captured = {}

        real_client = mod.httpx.AsyncClient

        class _CapturingClient:
            """Stands in for httpx.AsyncClient; records the constructor kwargs
            and never performs I/O (we only assert on the header wiring)."""

            def __init__(self, *args, **kwargs):
                captured.update(kwargs)

            async def aclose(self):
                pass

        mod.httpx.AsyncClient = _CapturingClient
        try:
            asyncio.run(a._get_client())
        finally:
            mod.httpx.AsyncClient = real_client
        assert captured.get("headers", {}).get("Authorization") == "Bearer sk-test-123"


# ---------------------------------------------------------------------------
# Worker clients: per-call api_key overrides the constructor default
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def worker_clients():
    """The two worker client modules, spec-loaded at import time above."""
    return _VWC, _MWC


class _Resp:
    status_code = 200

    def json(self):
        return {"id": "job-1"}

    def raise_for_status(self):
        pass


class _FakeWorkerClient:
    """An httpx.AsyncClient stand-in: one call site, records into the fake."""

    def __init__(self, fake):
        self._fake = fake

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None, headers=None):
        self._fake.calls.append(("post", url, headers))
        return _Resp()

    async def get(self, url, headers=None):
        self._fake.calls.append(("get", url, headers))
        return _Resp()

    async def delete(self, url, headers=None):
        self._fake.calls.append(("delete", url, headers))
        return _Resp()


class _FakeWorkerHttpx:
    """Stands in for httpx in the worker clients; records headers per call."""

    # The worker clients reference httpx.HTTPError in except clauses.
    HTTPError = type("HTTPError", (Exception,), {})

    def __init__(self):
        self.calls = []

    def AsyncClient(self, **kwargs):  # noqa: N802 - mirrors httpx.AsyncClient
        outer = self
        outer.calls.append(("init", kwargs))
        return _FakeWorkerClient(outer)


class TestWorkerClientPerCallKey:
    def test_video_submit_uses_per_call_key(self, worker_clients, monkeypatch):
        vwc, _ = worker_clients
        fake = _FakeWorkerHttpx()
        monkeypatch.setattr(vwc, "httpx", fake)
        client = vwc.HttpVideoWorkerClient(api_key="default-key")
        asyncio.run(
            client.submit("https://worker.example:8006", {"prompt": "x"}, api_key="row-key")
        )
        post = [c for c in fake.calls if c[0] == "post"][0]
        assert post[2] == {"X-Worker-Key": "row-key"}

    def test_video_submit_falls_back_to_default(self, worker_clients, monkeypatch):
        vwc, _ = worker_clients
        fake = _FakeWorkerHttpx()
        monkeypatch.setattr(vwc, "httpx", fake)
        client = vwc.HttpVideoWorkerClient(api_key="default-key")
        asyncio.run(
            client.submit("https://worker.example:8006", {"prompt": "x"})
        )
        post = [c for c in fake.calls if c[0] == "post"][0]
        assert post[2] == {"X-Worker-Key": "default-key"}

    def test_mesh_poll_uses_per_call_key(self, worker_clients, monkeypatch):
        _, mwc = worker_clients
        fake = _FakeWorkerHttpx()
        monkeypatch.setattr(mwc, "httpx", fake)
        client = mwc.HttpMeshWorkerClient(api_key="default-key")
        asyncio.run(
            client.poll("https://worker.example:8007", "job-1", api_key="row-key")
        )
        get = [c for c in fake.calls if c[0] == "get"][0]
        assert get[2] == {"X-Worker-Key": "row-key"}

    def test_no_key_anywhere_means_no_header(self, worker_clients, monkeypatch):
        vwc, _ = worker_clients
        fake = _FakeWorkerHttpx()
        monkeypatch.setattr(vwc, "httpx", fake)
        client = vwc.HttpVideoWorkerClient()
        asyncio.run(
            client.submit("https://worker.example:8006", {"prompt": "x"})
        )
        post = [c for c in fake.calls if c[0] == "post"][0]
        assert post[2] == {}


# ---------------------------------------------------------------------------
# inference.py: the proxy attaches the Bearer header per backend (source check)
# ---------------------------------------------------------------------------

class TestInferenceProxyAuth:
    """inference.py is spec-load-hostile (db chain), so pin the wiring by
    source inspection, mirroring test_register_upsert.py."""

    def test_make_inference_client_takes_backend_and_sets_header(self):
        src = (_TESTS / "services" / "inference.py").read_text()
        assert "def _make_inference_client(" in src
        sig = src[src.index("def _make_inference_client("):]
        sig = sig[: sig.index("):") + 2]
        assert "backend: Optional[Backend] = None" in sig
        assert "headers=self._backend_auth_headers(backend) if backend else None" in src

    def test_backend_auth_helper_exists(self):
        src = (_TESTS / "services" / "inference.py").read_text()
        assert "def _backend_auth_headers(" in src
        helper = src[src.index("def _backend_auth_headers("):]
        helper = helper[: helper.index("async def ")]
        assert "Authorization" in helper and "Bearer" in helper

    def test_every_proxy_call_passes_the_backend(self):
        """Every _make_inference_client / _backend_stream call site must hand
        over the backend so the header rides on it (no unauthenticated leaks)."""
        src = (_TESTS / "services" / "inference.py").read_text()
        import re

        calls = re.findall(r"_make_inference_client\(([^)]*)\)", src)
        # The definition itself is the only bare call without backend=.
        for c in calls:
            if "backend" not in c and "read_timeout" not in c:
                pytest.fail(f"_make_inference_client call without backend=: ({c})")
        streams = re.findall(r"_backend_stream\(([^)]*)\)", src)
        for s in streams:
            if "backend" not in s:
                pytest.fail(f"_backend_stream call without backend=: ({s})")

    def test_tokenize_call_carries_header(self):
        src = (_TESTS / "services" / "inference.py").read_text()
        assert "headers=self._backend_auth_headers(backend)" in src