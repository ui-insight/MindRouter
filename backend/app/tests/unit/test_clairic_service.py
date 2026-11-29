############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_clairic_service.py: Unit tests for the standalone
# System One: Extract server for Cloudflare's Clairic
# extraction model (clairic_service/). Must pass with NO gpu
# and NO torch — the model is replaced through the
# MODEL_FACTORY hook.
#
# Covers: refusing to start without a key, bearer auth (401),
# open liveness vs keyed health detail (incl. memory), the
# /v1/models shape, body size (413, declared and chunked),
# JSON/object checks (422), the response passed through with
# metadata, the engine's 422s (validation text never quotes
# the input), one request at a time, the bounded queue (503),
# inference failure → 500 without the error's text, request
# text never in the logs, the runtime's queue-full retry,
# disconnect cancelling the work, and env config parsing.
#
############################################################

"""Unit tests for the Clairic System One: Extract service."""

import asyncio
import logging
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from clairic_service import server  # noqa: E402
from clairic_service.server import (  # noqa: E402
    Busy,
    Gate,
    RequestRejected,
    ServiceConfig,
    describe_validation_error,
    retry_while_queue_full,
)

KEY = "test-clairic-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
SECRET = "SECRET-STATE-TEXT"
REQUEST = {"state": f"Invoice {SECRET}. Total: $1080.00.", "fields": {"total": {"type": "number", "decimals": 2}}}


class FakeEngine:
    """Stands in for the loaded Clairic runtime."""

    device = "cpu"
    revision = "2c161be5cc71bacd6605b99a8c07547e58cfa434"

    def __init__(self, config, delay=0.0, fail=None, reject=None, reply=None):
        self.config = config
        self.delay, self.fail, self.reject, self.reply = delay, fail, reject, reply
        self.calls = 0
        self.concurrent = 0
        self.max_concurrent = 0
        self.cancelled = 0

    async def predict(self, body):
        self.calls += 1
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail is not None:
                raise self.fail
            if self.reject is not None:
                raise RequestRejected(self.reject)
            if self.reply is not None:
                return self.reply
            return {"model": "clairic", "answers": {name: {"value": 1080.0, "confidence": 0.99, "p_null": 0.0}
                                                    for name in body.get("fields", {})},
                    "truncated": False,
                    "usage": {"state_tokens": 12, "image_tokens": 0, "schema_tokens": 20,
                              "input_tokens": 32, "output_tokens": 4, "passes": 1}}
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.concurrent -= 1

    def memory(self):
        return {"allocated_gib": 59.1, "peak_reserved_gib": 74.0}


@pytest.fixture
def make_client(monkeypatch):
    engines = []

    def build(engine_kwargs=None, **config_kwargs):
        config = ServiceConfig(api_key=KEY, device="cpu", **config_kwargs)

        def factory(cfg):
            engine = FakeEngine(cfg, **(engine_kwargs or {}))
            engines.append(engine)
            return engine

        monkeypatch.setattr(server, "MODEL_FACTORY", factory)
        return TestClient(server.create_app(config)), engines

    return build


# --- startup and auth ----------------------------------------------------------------------------

def test_refuses_to_start_without_key():
    with pytest.raises(SystemExit):
        server.create_app(ServiceConfig(api_key=None))


def test_allow_no_auth_serves_without_key(make_client, monkeypatch):
    monkeypatch.setattr(server, "MODEL_FACTORY", lambda cfg: FakeEngine(cfg))
    app = server.create_app(ServiceConfig(api_key=None, allow_no_auth=True))
    with TestClient(app) as client:
        assert client.post("/v1/extract", json=REQUEST).status_code == 200


def test_extract_requires_key(make_client):
    client, _ = make_client()
    with client:
        assert client.post("/v1/extract", json=REQUEST).status_code == 401
        assert client.post("/v1/extract", json=REQUEST, headers={"Authorization": "Bearer nope"}).status_code == 401
        assert client.get("/v1/models").status_code == 401


def test_health_liveness_vs_detail(make_client):
    client, _ = make_client()
    with client:
        assert client.get("/health").json() == {"status": "ok"}
        detail = client.get("/health", headers=AUTH).json()
        assert detail["status"] == "ok" and detail["model"] == "clairic"
        assert detail["revision"] == FakeEngine.revision
        assert detail["memory"]["peak_reserved_gib"] == 74.0
        assert detail["max_length"] == 65_273 and detail["running"] == 0 and detail["waiting"] == 0


def test_models_shape(make_client):
    client, _ = make_client()
    with client:
        models = client.get("/v1/models", headers=AUTH).json()["models"]
        assert models[0]["name"] == "clairic" and models[0]["revision"] == FakeEngine.revision


# --- request handling ----------------------------------------------------------------------------

def test_success_passes_runtime_reply_through(make_client):
    client, engines = make_client()
    with client:
        response = client.post("/v1/extract", json=REQUEST, headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert body["answers"]["total"]["value"] == 1080.0
    assert body["usage"]["input_tokens"] == 32 and body["truncated"] is False
    assert body["metadata"]["seconds"] >= 0
    assert engines[0].calls == 1


def test_body_is_passed_unchanged(make_client):
    seen = {}

    class Recording(FakeEngine):
        async def predict(self, body):
            seen.update(body)
            return await super().predict(body)

    client, _ = make_client()
    server.MODEL_FACTORY = lambda cfg: Recording(cfg)
    request = {**REQUEST, "options": {"include_quantiles": True}, "reference_date": "2026-11-29"}
    with client:
        assert client.post("/v1/extract", json=request, headers=AUTH).status_code == 200
    assert seen == request


def test_invalid_json_and_non_object(make_client):
    client, engines = make_client()
    with client:
        bad = client.post("/v1/extract", content=b"{not json", headers={**AUTH, "Content-Type": "application/json"})
        assert bad.status_code == 422 and "JSON" in bad.json()["detail"]
        array = client.post("/v1/extract", json=[1, 2], headers=AUTH)
        assert array.status_code == 422 and "object" in array.json()["detail"]
    assert engines[0].calls == 0


def test_body_too_large_declared(make_client):
    client, engines = make_client(max_body_bytes=2048)
    with client:
        response = client.post("/v1/extract", json={**REQUEST, "state": "x" * 4096}, headers=AUTH)
    assert response.status_code == 413
    assert engines[0].calls == 0


def test_body_too_large_chunked(make_client):
    client, engines = make_client(max_body_bytes=2048)

    def chunks():
        for _ in range(10):
            yield b"x" * 512

    with client:
        response = client.post("/v1/extract", content=chunks(), headers=AUTH)
    assert response.status_code == 413
    assert engines[0].calls == 0


def test_engine_rejection_is_422_with_message(make_client):
    client, _ = make_client(engine_kwargs={"reject": "fields.total: decimals must be between 0 and 12"})
    with client:
        response = client.post("/v1/extract", json=REQUEST, headers=AUTH)
    assert response.status_code == 422
    assert response.json()["detail"] == "fields.total: decimals must be between 0 and 12"


def test_inference_failure_is_500_without_text(make_client, caplog):
    client, _ = make_client(engine_kwargs={"fail": RuntimeError("CUDA error while reading " + SECRET)})
    with caplog.at_level(logging.INFO, logger="clairic_service"), client:
        response = client.post("/v1/extract", json=REQUEST, headers=AUTH)
    assert response.status_code == 500 and response.json()["detail"] == "inference failed"
    assert SECRET not in response.text
    assert "RuntimeError" in caplog.text
    assert SECRET not in caplog.text


def test_non_dict_reply_is_500(make_client):
    client, _ = make_client(engine_kwargs={"reply": ["not", "a", "dict"]})
    with client:
        assert client.post("/v1/extract", json=REQUEST, headers=AUTH).status_code == 500


def test_request_text_never_logged_on_success(make_client, caplog):
    client, _ = make_client()
    with caplog.at_level(logging.DEBUG), client:
        assert client.post("/v1/extract", json=REQUEST, headers=AUTH).status_code == 200
    assert "clairic_request" in caplog.text
    assert SECRET not in caplog.text


# --- one at a time, bounded queue ----------------------------------------------------------------

def test_requests_run_one_at_a_time(make_client):
    client, engines = make_client(engine_kwargs={"delay": 0.05})
    results = []
    with client:
        threads = [threading.Thread(target=lambda: results.append(
            client.post("/v1/extract", json=REQUEST, headers=AUTH).status_code)) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert results == [200] * 5
    assert engines[0].calls == 5 and engines[0].max_concurrent == 1


def test_full_queue_is_503_with_retry_after(make_client):
    client, engines = make_client(engine_kwargs={"delay": 0.3}, max_queue=1)
    statuses = []
    headers = []

    def call():
        response = client.post("/v1/extract", json=REQUEST, headers=AUTH)
        statuses.append(response.status_code)
        headers.append(response.headers.get("Retry-After"))

    with client:
        threads = [threading.Thread(target=call) for _ in range(4)]
        for t in threads:
            t.start()
            time.sleep(0.02)
        for t in threads:
            t.join()
    # One runs, one waits, the rest are turned away.
    assert statuses.count(200) == 2 and statuses.count(503) == 2
    assert "1" in headers
    assert client.app.state.stats.rejected_busy == 2


def test_gate_counts_and_zero_queue():
    async def scenario():
        gate = Gate(max_queue=0)
        release = asyncio.Event()

        async def slow():
            await release.wait()
            return "done"

        first = asyncio.ensure_future(gate.run(slow))
        await asyncio.sleep(0)
        assert gate.running == 1 and gate.waiting == 0
        with pytest.raises(Busy):
            await gate.run(slow)
        release.set()
        assert await first == "done"
        assert gate.running == 0 and gate.waiting == 0
        # Idle again: a new request is admitted even with no queue.
        assert await gate.run(lambda: asyncio.sleep(0, result="again")) == "again"

    asyncio.run(scenario())


def test_cancelled_waiter_leaves_the_queue():
    async def scenario():
        gate = Gate(max_queue=1)
        release = asyncio.Event()

        async def slow():
            await release.wait()

        running = asyncio.ensure_future(gate.run(slow))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(gate.run(slow))
        await asyncio.sleep(0)
        assert gate.waiting == 1
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert gate.waiting == 0
        release.set()
        await running

    asyncio.run(scenario())


def test_disconnect_cancels_the_work():
    class Gone:
        async def is_disconnected(self):
            return True

    cancelled = []

    async def work():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def scenario():
        with pytest.raises(server.ClientGone):
            await server._unless_disconnected(Gone(), work(), poll_seconds=0.01)
        await asyncio.sleep(0.01)

    asyncio.run(scenario())
    assert cancelled == [True]


# --- the runtime's queue-full and validation errors ----------------------------------------------

class QueueFull(RuntimeError):
    pass


def test_retry_while_queue_full_waits_for_the_slot():
    attempts = []

    async def call():
        attempts.append(1)
        if len(attempts) < 3:
            raise QueueFull("Clairic inference queue is full")
        return "ok"

    result = asyncio.run(retry_while_queue_full(call, lambda e: isinstance(e, QueueFull),
                                                deadline_seconds=1, interval=0.001))
    assert result == "ok" and len(attempts) == 3


def test_retry_while_queue_full_gives_up_as_busy():
    async def call():
        raise QueueFull()

    with pytest.raises(Busy):
        asyncio.run(retry_while_queue_full(call, lambda e: isinstance(e, QueueFull),
                                           deadline_seconds=0.02, interval=0.005))


def test_retry_while_queue_full_passes_other_errors():
    async def call():
        raise ValueError("other")

    with pytest.raises(ValueError):
        asyncio.run(retry_while_queue_full(call, lambda e: isinstance(e, QueueFull)))


def test_validation_error_never_quotes_input():
    pydantic = pytest.importorskip("pydantic")

    class Model(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="forbid")
        state: pydantic.StrictStr
        fields: dict

    try:
        Model.model_validate({"state": 12345, "fields": {}, "stray": SECRET})
    except pydantic.ValidationError as error:
        text = describe_validation_error(error)
    assert "state" in text and "stray" in text
    assert SECRET not in text and "12345" not in text


def test_describe_validation_error_survives_odd_objects():
    assert describe_validation_error(object()) == "invalid request"


# --- configuration -------------------------------------------------------------------------------

def test_config_from_env(monkeypatch):
    monkeypatch.setenv("CLAIRIC_API_KEY", " k ")
    monkeypatch.setenv("CLAIRIC_PORT", "18001")
    monkeypatch.setenv("CLAIRIC_MAX_LENGTH", "32768")
    monkeypatch.setenv("CLAIRIC_MAX_QUEUE", "0")
    monkeypatch.setenv("CLAIRIC_MEMORY_FRACTION", "0.5")
    monkeypatch.setenv("CLAIRIC_REVISION", "2c161be5cc71bacd6605b99a8c07547e58cfa434")
    config = ServiceConfig.from_env()
    assert config.api_key == "k" and config.port == 18001 and config.max_length == 32768
    assert config.max_queue == 0 and config.memory_fraction == 0.5
    assert config.revision.startswith("2c161be5") and config.model == "Cloudflare/clairic"


def test_config_defaults(monkeypatch):
    for name in ("CLAIRIC_MAX_LENGTH", "CLAIRIC_MEMORY_FRACTION", "CLAIRIC_MAX_QUEUE", "CLAIRIC_PORT"):
        monkeypatch.delenv(name, raising=False)
    config = ServiceConfig.from_env()
    assert config.max_length == 65_273 and config.memory_fraction is None
    assert config.max_queue == 32 and config.port == 18011


@pytest.mark.parametrize("name,value", [
    ("CLAIRIC_MAX_LENGTH", "70000"),
    ("CLAIRIC_MAX_LENGTH", "100"),
    ("CLAIRIC_PORT", "abc"),
    ("CLAIRIC_MEMORY_FRACTION", "1.5"),
    ("CLAIRIC_MEMORY_FRACTION", "half"),
    ("CLAIRIC_MAX_QUEUE", "-1"),
])
def test_config_rejects_bad_values(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit):
        ServiceConfig.from_env()


def test_a_long_wait_in_the_queue_is_busy():
    async def scenario():
        gate = Gate(max_queue=5, queue_timeout=0.05)
        release = asyncio.Event()

        async def slow():
            await release.wait()

        running = asyncio.ensure_future(gate.run(slow))
        await asyncio.sleep(0)
        with pytest.raises(Busy):
            await gate.run(slow)
        assert gate.waiting == 0 and gate.running == 1
        release.set()
        await running
        assert gate.running == 0

    asyncio.run(scenario())


def test_the_place_of_a_woken_waiter_is_kept():
    """Between a release and the woken waiter running, the lock is free but the
    waiter still holds its place: one newcomer may wait behind it, a second
    is turned away (reading the lock instead of the counts let both in)."""
    async def scenario():
        gate = Gate(max_queue=1)
        first_done, second_done = asyncio.Event(), asyncio.Event()

        async def first():
            await first_done.wait()

        async def second():
            await second_done.wait()
            return "second"

        running = asyncio.ensure_future(gate.run(first))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(gate.run(second))
        await asyncio.sleep(0)
        first_done.set()
        await running                                  # lock released; the waiter has not run yet
        assert gate.running + gate.waiting == 1         # the waiter holds its place either way
        newcomer = asyncio.ensure_future(gate.run(second))
        await asyncio.sleep(0)
        with pytest.raises(Busy):
            await gate.run(second)
        second_done.set()
        assert await waiter == "second" and await newcomer == "second"
        assert gate.running == 0 and gate.waiting == 0

    asyncio.run(scenario())


def test_queue_timeout_config(monkeypatch):
    monkeypatch.setenv("CLAIRIC_QUEUE_TIMEOUT", "0")
    assert ServiceConfig.from_env().queue_timeout == 0.0
    monkeypatch.delenv("CLAIRIC_QUEUE_TIMEOUT")
    assert ServiceConfig.from_env().queue_timeout == 60.0


def test_the_engine_validates_once_and_retries_the_validated_request():
    source = (Path(__file__).resolve().parents[4] / "clairic_service" / "server.py").read_text()
    block = source.split("async def predict(self, body", 1)[1].split("\n    def ", 1)[0]
    assert "request = self._validate(body)" in block and "predict_async(request)" in block

