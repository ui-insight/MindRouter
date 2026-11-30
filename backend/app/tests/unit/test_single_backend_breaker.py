############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_single_backend_breaker.py: one request must not take a
#     single-backend model offline.
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Covers the 2026-11-28/29 gpt-oss-20b outage.

A tool-calling request with a fixed seed made vLLM's gpt-oss ("harmony") output
parser fail with a 500 on every attempt. gpt-oss-20b has one backend, so the
gateway retried that same backend three times, and each 500 was charged to its
circuit breaker (threshold 3): one request made the model unavailable to every
user, over and over for two hours.

Now (services/inference.py, both retry paths):
* a request charges a backend's breaker at most once, however often it is
  retried there (_charge_live_failure);
* a 5xx that says the engine could not parse the model's own output is never
  charged; one retry is allowed (a request without a seed samples anew), and
  the same error twice stops with a clear 502 (model_output_unparseable).
"""

import asyncio
import pathlib
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

HARMONY_20B = ('{"error":{"message":"unexpected tokens remaining in message header: '
               'Some(\\"to=functions.bash\\")","type":"InternalServerError","param":null,"code":500}}')
HARMONY_120B = ('{"error":{"message":"Unexpected token 200002 while expecting start token 200006",'
                '"type":"InternalServerError","param":null,"code":500}}')
GENERIC_500 = "Internal Server Error"


def _inference_src() -> str:
    return (pathlib.Path(__file__).resolve().parents[2] / "services" / "inference.py").read_text()


# --------------------------------------------------------------------------
# The retry loop, end to end, against one fake backend
# --------------------------------------------------------------------------


class _Registry:
    def __init__(self):
        self.failures = []
        self.successes = []

    async def report_live_failure(self, backend_id):
        self.failures.append(backend_id)

    async def report_live_success(self, backend_id):
        self.successes.append(backend_id)


class _Scheduler:
    def __init__(self):
        self.released = 0

    async def on_job_failed(self, job, backend_id):
        self.released += 1


class _Latency:
    async def record_latency(self, backend_id, ms):
        pass

    async def record_ttft(self, backend_id, ms):
        pass


def _status_error(status_code: int, body: str) -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://aspen3.hpc.uidaho.edu:8003/v1/chat/completions")
    response = httpx.Response(status_code, text=body, request=request)
    return httpx.HTTPStatusError(f"Server error '{status_code}'", request=request, response=response)


def _service(monkeypatch, bodies, backends=(18,)):
    """An InferenceService whose only collaborators are fakes.

    ``bodies`` is what each attempt's backend answers: a 5xx body (str), or
    None for success. ``backends`` are the model's backends; routing excludes
    the ones already tried and, like the real router, falls back to them when
    nothing else is left.
    """
    from backend.app.services import inference as inf

    async def _noop(*args, **kwargs):
        return None

    for name in ("apply_reasoning_history_policy", "apply_reasoning_policy", "apply_sampling_policy"):
        monkeypatch.setattr(inf, name, _noop)

    svc = object.__new__(inf.InferenceService)
    svc._settings = SimpleNamespace(
        backend_retry_max_attempts=3,
        backend_request_timeout_per_attempt=180,
        backend_image_request_timeout=600,
        backend_request_fault_detection=True,
        backend_timeout_trips_breaker=False,
        backend_retry_on_timeout=False,
    )
    svc._registry = _Registry()
    svc._scheduler = _Scheduler()
    svc._latency_tracker = _Latency()
    svc.attempts = []
    answers = list(bodies)

    async def route(job, user, modality, exclude_backend_ids=None, max_wait=None):
        free = [b for b in backends if not exclude_backend_ids or b not in exclude_backend_ids]
        if not free:
            raise HTTPException(503, "no routable backend")
        return SimpleNamespace(id=free[0], engine="vllm"), None

    async def proxy(request, backend):
        svc.attempts.append(backend.id)
        body = answers.pop(0)
        if body is None:
            return {"ok": True}
        raise _status_error(500, body)

    async def proxy_stream(request, backend):
        svc.attempts.append(backend.id)
        body = answers.pop(0)
        if body is not None:
            raise _status_error(500, body)
        yield {"chunk": 1}

    svc._route_request = route
    svc._proxy_chat_request = proxy
    svc._proxy_stream_request = proxy_stream
    return svc


JOB = SimpleNamespace(model="openai/gpt-oss-20b", request_id="req-1")
REQUEST = SimpleNamespace(response_format=None)


def _run(svc):
    return asyncio.run(svc._proxy_with_retry(REQUEST, JOB, user=None))


def _run_stream(svc):
    async def consume():
        return [chunk async for chunk, _backend in svc._proxy_stream_with_retry(REQUEST, JOB, user=None)]
    return asyncio.run(consume())


class TestOneRequestCannotOpenTheBreaker:
    def test_the_incident_request_is_stopped_on_the_repeat_and_never_charged(self, monkeypatch):
        svc = _service(monkeypatch, [HARMONY_20B, HARMONY_20B, HARMONY_20B])
        with pytest.raises(HTTPException) as e:
            _run(svc)
        assert e.value.status_code == 502
        assert e.value.detail["error"]["code"] == "model_output_unparseable"
        assert svc.attempts == [18, 18], "the third, identical attempt is not sent"
        assert svc._registry.failures == [], "the backend did nothing wrong"
        assert svc._scheduler.released == 2, "every attempt's slot is released"

    def test_a_parse_error_that_does_not_repeat_is_retried_and_succeeds(self, monkeypatch):
        """Without a fixed seed the retry samples anew and usually works."""
        svc = _service(monkeypatch, [HARMONY_20B, None])
        response, backend = _run(svc)
        assert response == {"ok": True} and backend.id == 18
        assert svc._registry.failures == [] and svc._registry.successes == [18]

    def test_different_parse_errors_use_all_attempts_but_charge_nothing(self, monkeypatch):
        svc = _service(monkeypatch, [HARMONY_20B, HARMONY_120B, HARMONY_20B.replace("bash", "submit")])
        with pytest.raises(HTTPException) as e:
            _run(svc)
        assert e.value.status_code == 502 and "All 3 backend attempts failed" in e.value.detail
        assert svc._registry.failures == []

    def test_a_generic_500_on_the_only_backend_charges_it_once(self, monkeypatch):
        """Three strikes from one request opened the breaker; now it is one."""
        svc = _service(monkeypatch, [GENERIC_500, GENERIC_500, GENERIC_500])
        with pytest.raises(HTTPException) as e:
            _run(svc)
        assert e.value.status_code == 502
        assert svc.attempts == [18, 18, 18], "a transient 5xx is still retried"
        assert svc._registry.failures == [18]

    def test_with_two_backends_each_is_charged_once(self, monkeypatch):
        svc = _service(monkeypatch, [GENERIC_500, GENERIC_500, GENERIC_500], backends=(16, 21))
        with pytest.raises(HTTPException):
            _run(svc)
        assert sorted(svc._registry.failures) == [16, 21]

    def test_parse_errors_on_two_backends_are_not_called_an_invalid_request(self, monkeypatch):
        """gpt-oss-120b has two backends. The same parse error on both used to
        match "same error on a different backend" and return a 422 blaming the
        caller's JSON schema; it is the model's output, not the request."""
        svc = _service(monkeypatch, [HARMONY_120B, HARMONY_120B], backends=(16, 21))
        with pytest.raises(HTTPException) as e:
            _run(svc)
        assert e.value.status_code == 502
        assert e.value.detail["error"]["code"] == "model_output_unparseable"
        assert svc._registry.failures == []

    def test_streaming_path_behaves_the_same(self, monkeypatch):
        svc = _service(monkeypatch, [HARMONY_20B, HARMONY_20B, HARMONY_20B])
        with pytest.raises(HTTPException) as e:
            _run_stream(svc)
        assert e.value.status_code == 502
        assert e.value.detail["error"]["code"] == "model_output_unparseable"
        assert svc.attempts == [18, 18] and svc._registry.failures == []

        svc = _service(monkeypatch, [GENERIC_500, GENERIC_500, GENERIC_500])
        with pytest.raises(HTTPException):
            _run_stream(svc)
        assert svc._registry.failures == [18]

        svc = _service(monkeypatch, [HARMONY_20B, None])
        assert _run_stream(svc) == [{"chunk": 1}]
        assert svc._registry.failures == []


# --------------------------------------------------------------------------
# The classifier and the wiring
# --------------------------------------------------------------------------


class TestClassifier:
    @pytest.fixture
    def svc(self):
        from backend.app.services import inference as inf

        return object.__new__(inf.InferenceService)

    @pytest.mark.parametrize("body", [HARMONY_20B, HARMONY_120B,
                                      "openai_harmony.HarmonyError: something else entirely"])
    def test_harmony_parser_failures_are_output_parse_faults(self, svc, body):
        assert svc._is_output_parse_fault(_status_error(500, body)) is True

    @pytest.mark.parametrize("body", [GENERIC_500, "", "EngineDeadError: EngineCore died",
                                      "CUDA error: an illegal memory access was encountered"])
    def test_other_5xx_are_not(self, svc, body):
        assert svc._is_output_parse_fault(_status_error(500, body)) is False

    def test_the_breaker_is_charged_only_through_the_once_per_request_helper(self):
        src = _inference_src()
        assert src.count("self._registry.report_live_failure(") == 1
        assert src.count("await self._charge_live_failure(backend.id, charged_backends)") == 5
        assert src.count("charged_backends: Set[int] = set()") == 2

    def test_both_retry_paths_check_for_parse_faults_before_request_faults(self):
        src = _inference_src()
        assert src.count("self._is_output_parse_fault(e)") == 2
        for path in ("async def _proxy_with_retry", "async def _proxy_stream_with_retry"):
            start = src.index(path)
            body = src[start:src.index("raise HTTPException(\n            status_code=status.HTTP_502_BAD_GATEWAY", start)]
            assert body.index("self._is_output_parse_fault(e)") < body.index("self._is_request_fault("), path
