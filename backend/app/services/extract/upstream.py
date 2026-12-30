############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/extract/upstream.py: forward a System One: Extract
#     request to an extraction server (clairic_service) and
#     check what comes back.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Extraction servers, as the admin setting ``extract.upstreams`` names them::

    {"clairic": {"url": "https://marten.hpc.uidaho.edu:8001", "api_key": "...",
                 "model": "clairic", "timeout": 120, "images": true, "documents": true}}

``url`` is the server root (``/v1/extract`` is appended); ``model`` is the name
sent upstream (``null`` omits it); ``images`` / ``documents`` say whether the
server takes those inputs. ``replicas`` lists more copies of the same model,
each ``{"url": ..., "api_key": ...}``; the other keys are shared.

A server registered as a backend with engine ``extract`` and the same URL is
health-polled and skipped while down (``registry.extract_server_state``).
Registered copies are scheduled like LLM backends
(core/scheduler/upstream_dispatch.py): fair share, the least busy healthy copy,
each copy's ``max_concurrent``, and failover to another copy. A model with no
usable registered copy is dialed directly at its first unregistered address.

The reply is not trusted: its answers must be exactly the requested fields,
its scores probabilities, its token counts plausible. By default the runtime's
diagnostic keys (how it reached an answer) are removed, so callers see
Cloudflare's documented shape whichever runtime version answered.
"""
from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from backend.app.core import server_keys
from backend.app.logging_config import get_logger
from backend.app.services.decisions.systemone import SystemOneValidationError
from backend.app.services.decisions.upstream import _detail_text, parse_replicas

from . import ExtractBackendError

logger = get_logger(__name__)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,99}$")
DEFAULT_TIMEOUT = 120.0
# PDF pages and the first request of a new field-type combination take seconds.
MAX_TIMEOUT = 300.0
_KEYS = {"url", "api_key", "model", "timeout", "images", "documents", "replicas"}

USAGE_KEYS = ("state_tokens", "image_tokens", "schema_tokens", "input_tokens", "output_tokens", "passes")
# Token counts land in INT columns. Clairic's ``input_tokens`` re-counts the
# state for every field task (a 64-field schema over a long document is
# legitimately millions), so only the column's range is a sanity bound.
MAX_COUNT = 2_147_483_647
# The answer keys Cloudflare documents (and the runtime emits for callers).
# Everything else the local runtime attaches (decoder, raw, tokens,
# log_probability, *_method, identifier_spelling_attempt, failure_reason ...)
# is how it reached the answer, removed unless extract.diagnostics is on.
ANSWER_KEYS = frozenset({
    "type", "value", "guess", "valid", "complete", "confidence", "confidences", "p_null", "p_nulls",
    "span", "spans", "steps", "quantiles", "mean", "median", "p10", "p90", "p_below", "p_above", "unit",
})
# Where answers nest inside an answer (forecast steps, object members, list items).
_NESTED_ANSWER_KEYS = ("steps", "fields", "items", "answers")
_PROBABILITY_KEYS = ("confidence", "p_null", "p_below", "p_above")
_PROBABILITY_LISTS = ("confidences", "p_nulls")


@dataclass(frozen=True)
class ExtractUpstream:
    name: str                 # what callers send in ``model``
    url: str                  # server root; /v1/extract is appended
    api_key: str | None = None
    model: str | None = None  # sent upstream as ``model``; None omits the field
    timeout: float = DEFAULT_TIMEOUT
    images: bool = False      # the server accepts ``images``
    documents: bool = False   # the server accepts ``documents`` (PDFs)
    # More copies of the same model: ((url, api_key), ...). Kept out of repr: they carry keys.
    replicas: tuple = field(default=(), repr=False)

    @property
    def servers(self) -> tuple:
        """Every copy of the model as (url, api_key), its own url first."""
        return ((self.url, self.api_key), *self.replicas)


def parse_extract_upstreams(raw: Any) -> tuple[dict[str, ExtractUpstream], list[str]]:
    """Validate ``extract.upstreams``. Returns (upstreams, problems); an entry
    with a problem is left out rather than half-applied."""
    if raw in (None, "", {}):
        return {}, []
    if not isinstance(raw, dict):
        return {}, ["upstreams must be a JSON object keyed by model name"]
    out: dict[str, ExtractUpstream] = {}
    problems: list[str] = []
    for name, spec in raw.items():
        if not isinstance(name, str) or not _NAME_RE.match(name):
            problems.append(f"{name!r}: not a valid model name")
            continue
        if not isinstance(spec, dict):
            problems.append(f"{name}: must be an object with a 'url'")
            continue
        unknown = set(spec) - _KEYS
        if unknown:
            problems.append(f"{name}: unknown keys {sorted(unknown)}")
            continue
        url = spec.get("url")
        if not isinstance(url, str) or not re.match(r"^https?://[^\s/]+", url):
            problems.append(f"{name}: 'url' must be an http(s) URL")
            continue
        api_key, model, timeout = spec.get("api_key"), spec.get("model"), spec.get("timeout", DEFAULT_TIMEOUT)
        if api_key is not None and (not isinstance(api_key, str) or not api_key.strip()):
            problems.append(f"{name}: 'api_key' must be a non-empty string or null")
            continue
        if model is not None and (not isinstance(model, str) or not model.strip()):
            problems.append(f"{name}: 'model' must be a non-empty string or null")
            continue
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT:
            problems.append(f"{name}: 'timeout' must be a number of seconds up to {int(MAX_TIMEOUT)}")
            continue
        flags = {}
        for flag in ("images", "documents"):
            value = spec.get(flag, False)
            if not isinstance(value, bool):
                problems.append(f"{name}: '{flag}' must be true or false")
                break
            flags[flag] = value
        else:
            replicas, problem = parse_replicas(name, spec.get("replicas"), url)
            if problem:
                problems.append(problem)
                continue
            out[name] = ExtractUpstream(name=name, url=url.rstrip("/"), api_key=api_key, model=model,
                                        timeout=float(timeout), replicas=replicas, **flags)
    return out, problems


@dataclass
class ExtractAnswer:
    answers: dict[str, Any]
    truncated: bool
    usage: dict[str, int]
    upstream_model: str | None
    state_text: str | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def input_tokens(self) -> int:
        return self.usage.get("input_tokens", 0)

    @property
    def output_tokens(self) -> int:
        return self.usage.get("output_tokens", 0)

    @property
    def billable_input(self) -> int:
        """Input tokens to charge: the state and images once, plus every
        field's own prompt (``schema_tokens``). ``input_tokens`` counts the
        state again for each field task, which the server reads once from its
        prefix cache; MindRouter does not charge cached tokens twice (as the
        decisions API does not). Falls back to ``input_tokens``."""
        state, schema = self.usage.get("state_tokens"), self.usage.get("schema_tokens")
        if isinstance(state, int) and isinstance(schema, int):
            once = state + self.usage.get("image_tokens", 0) + schema
            return min(once, self.input_tokens) if self.input_tokens else once
        return self.input_tokens


class ExtractUpstreamBackend:
    name = "systemone_extract_upstream"

    def __init__(self) -> None:
        # upstream name -> (limit, semaphore), shared by every request in this process
        self._gates: dict[str, tuple[int, asyncio.Semaphore]] = {}

    def _gate(self, name: str, limit: int) -> asyncio.Semaphore:
        limit = max(1, int(limit))
        current = self._gates.get(name)
        if current is None or current[0] != limit:
            current = (limit, asyncio.Semaphore(limit))
            self._gates[name] = current
        return current[1]

    async def extract(self, upstream: ExtractUpstream, payload: dict[str, Any], field_names: list[str], *,
                      concurrency: int | None = 4) -> ExtractAnswer:
        """Send one request to ``upstream.url``. ``concurrency`` bounds the
        requests this process sends that model at once; None means the caller
        already holds a scheduler slot on this server (upstream_dispatch.py),
        whose fleet-wide ``max_concurrent`` is the limit instead."""
        body = dict(payload)
        if upstream.model is not None:
            body["model"] = upstream.model
        else:
            body.pop("model", None)
        headers = {"Content-Type": "application/json"}
        if upstream.api_key:
            headers["Authorization"] = f"Bearer {upstream.api_key}"
        from backend.app.settings import get_settings

        verify = bool(getattr(get_settings(), "internal_tls_verify", True))
        timeout = httpx.Timeout(connect=10.0, read=upstream.timeout, write=30.0, pool=10.0)
        gate = None if concurrency is None else self._gate(upstream.name, concurrency)
        if gate is not None:
            try:
                # Waiting for a slot is bounded too: past the timeout the server is busy, not sick.
                await asyncio.wait_for(gate.acquire(), upstream.timeout)
            except asyncio.TimeoutError:
                raise ExtractBackendError(f"extraction model '{upstream.name}' is busy", 503) from None
        try:
            async with server_keys.client(timeout=timeout, verify=verify) as client:
                resp = await client.post(f"{upstream.url}/v1/extract", json=body, headers=headers)
        except httpx.TimeoutException as e:
            logger.warning("extract_upstream_timeout", upstream=upstream.name)
            raise ExtractBackendError(f"extraction model '{upstream.name}' timed out", 504) from e
        except httpx.HTTPError as e:
            logger.warning("extract_upstream_unreachable", upstream=upstream.name, error_type=type(e).__name__)
            raise ExtractBackendError(f"extraction model '{upstream.name}' is unreachable", 502) from e
        finally:
            if gate is not None:
                gate.release()

        if resp.status_code in (400, 413, 422):
            # The server refused the request's content: the caller's to fix. Its
            # wording goes back to the caller (it is about their own request),
            # never into the audit row or the logs.
            detail = _detail_text(resp)
            if "PDF pages and images together" in detail:
                # A PDF the gateway could not count: same advice as the gateway's own refusal.
                from .wire import long_pdf_advice

                detail = f"{detail.rstrip('. ')}. {long_pdf_advice()}"
            raise SystemOneValidationError(
                [{"loc": ["body"], "type": "value_error",
                  "msg": f"rejected by extraction model '{upstream.name}': {detail}"}],
                audit_message=f"rejected by extraction model '{upstream.name}' (HTTP {resp.status_code})",
            )
        if resp.status_code in (429, 503, 529):
            raise ExtractBackendError(f"extraction model '{upstream.name}' is busy", 503)
        if resp.status_code != 200:
            # 401/403 here means MindRouter's configured key is wrong, not the caller's.
            logger.warning("extract_upstream_http_error", upstream=upstream.name, status=resp.status_code)
            raise ExtractBackendError(f"extraction model '{upstream.name}' returned HTTP {resp.status_code}", 502)
        try:
            data = resp.json()
        except ValueError as e:
            raise ExtractBackendError(f"extraction model '{upstream.name}' returned a malformed reply", 502) from e
        return check_reply(upstream.name, data, field_names)


def _prob(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value) and -1e-6 <= value <= 1 + 1e-6


def check_reply(name: str, data: Any, field_names: list[str]) -> ExtractAnswer:
    """Verify an extraction server's reply against the request."""
    def bad(why: str) -> ExtractBackendError:
        logger.warning("extract_upstream_bad_reply", upstream=name, reason=why)
        return ExtractBackendError(f"extraction model '{name}' returned an invalid reply ({why})", 502)

    if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
        raise bad("no answers")
    answers = data["answers"]
    if set(answers) != set(field_names):
        raise bad("answer names do not match the fields")
    for fname, answer in answers.items():
        if not isinstance(answer, dict):
            raise bad(f"answer '{fname}' is not an object")
        for key in _PROBABILITY_KEYS:
            if key in answer and not _prob(answer[key]):
                raise bad(f"'{fname}'.{key} is not a probability")
        for key in _PROBABILITY_LISTS:
            values = answer.get(key)
            if values is not None and (not isinstance(values, list) or not all(_prob(v) for v in values)):
                raise bad(f"'{fname}'.{key} is not a list of probabilities")

    raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    usage: dict[str, int] = {}
    for key in USAGE_KEYS:
        value = raw_usage.get(key)
        if value is None:
            continue
        # Charged to the caller's quota and stored in an INT column.
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise bad(f"usage.{key} is not a count")
        if value > MAX_COUNT:
            raise bad(f"usage.{key} is implausibly large")
        usage[key] = int(value)
    truncated = data.get("truncated", False)
    if not isinstance(truncated, bool):
        raise bad("truncated is not true or false")
    state_text = data.get("state_text") if isinstance(data.get("state_text"), str) else None
    model = data.get("model") if isinstance(data.get("model"), str) else None
    return ExtractAnswer(answers=answers, truncated=truncated, usage=usage, upstream_model=model,
                         state_text=state_text)


def is_diagnostic(key: str) -> bool:
    return key not in ANSWER_KEYS and key not in _NESTED_ANSWER_KEYS


def strip_diagnostics(answer: Any) -> Any:
    """An answer with only Cloudflare's documented keys (``ANSWER_KEYS``).
    Recurses only into places that hold answers (never into ``value``: an
    ``object`` field's value is the caller's own member names)."""
    if not isinstance(answer, dict):
        return answer
    out = {}
    for key, value in answer.items():
        if is_diagnostic(key):
            continue
        if key in _NESTED_ANSWER_KEYS:
            if isinstance(value, list):
                value = [strip_diagnostics(v) for v in value]
            elif isinstance(value, dict):
                value = {k: strip_diagnostics(v) for k, v in value.items()}
        out[key] = value
    return out


def remap_spans(answer: Any, mapper) -> Any:
    """Translate ``span`` / ``spans`` from the text the model saw to the
    caller's original state (``mapper(offset) -> offset | None``). A span that
    starts or ends inside a redacted value becomes None."""
    if not isinstance(answer, dict):
        return answer

    def one(span: Any) -> Any:
        if (isinstance(span, list) and len(span) == 2 and all(isinstance(v, int) and not isinstance(v, bool)
                                                              for v in span)):
            start, end = mapper(span[0]), mapper(span[1])
            return None if start is None or end is None else [start, end]
        return span

    out = dict(answer)
    if "span" in out:
        out["span"] = one(out["span"])
    if isinstance(out.get("spans"), list):
        out["spans"] = [one(s) for s in out["spans"]]
    for key in _NESTED_ANSWER_KEYS:
        value = out.get(key)
        if isinstance(value, list):
            out[key] = [remap_spans(v, mapper) for v in value]
        elif isinstance(value, dict):
            out[key] = {k: remap_spans(v, mapper) for k, v in value.items()}
    return out
