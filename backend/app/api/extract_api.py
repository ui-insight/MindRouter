############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# api/extract_api.py: POST /v1/systemone/extract (alias
#     /v1/extract) — typed extraction, Cloudflare Clairic's
#     "System One: Extract" wire format.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""POST /v1/systemone/extract (alias /v1/extract) and GET /v1/extract/models.

A state (text, JSON, images, PDFs) and a schema of typed fields in; one typed
value per field out, with a confidence, a null probability and, for text, the
span it came from. The request and response are Cloudflare Clairic's, so code
written for Workers AI or Cloudflare's Python helper works by changing the base
URL and the key.

Operationally this is ``/v1/systemone`` again: an enable switch, a default
model, admin-managed servers with fallbacks, a monitored backend (engine
``extract``) with a circuit breaker, quota and RPM before any GPU work, an audit
row with the request's shape (and, under the audit policy, the request and the
answer, services/systemone_audit.py, as for LLM requests), DLP under the site's
policy (services/systemone_dlp.py), a request id and metrics. Logs never carry
the request's text.

See docs/extract-api.md.
"""
from __future__ import annotations

import asyncio
import dataclasses
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from prometheus_client import Counter, Histogram
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.auth import authenticate_request
from backend.app.api.voice_api import _check_quota
from backend.app.core import redis_client
from backend.app.core.client_ip import get_client_ip
from backend.app.core.limit_errors import LimitExceeded
from backend.app.core.rpm_limits import enforce_model_rpm
from backend.app.core.scheduler.queue import JobModality
from backend.app.core.scheduler.upstream_dispatch import (
    NoReplica,
    ReplicasBusy,
    ServerPlan,
    UpstreamDispatch,
    estimate_tokens,
    job_model,
    run_on_replicas,
)
from backend.app.core.telemetry.registry import get_registry
from backend.app.db import crud
from backend.app.db.models import ApiKey, Modality, User
from backend.app.db.session import get_async_db
from backend.app.logging_config import bind_request_context, get_logger
from backend.app.services import systemone_audit, systemone_dlp
from backend.app.services.decisions.systemone import SystemOneValidationError
from backend.app.services.extract import (
    LATEST_ALIASES,
    ExtractBackendError,
    get_extract_backend,
    get_extract_config,
    resolve_name,
)
from backend.app.services.extract.upstream import remap_spans, strip_diagnostics
from backend.app.services.extract.wire import (
    ExtractWire,
    check_pdf_pages,
    field_text,
    redact_fields,
    validate_extract,
)

logger = get_logger(__name__)

router = APIRouter(tags=["extract"])

EXTRACT_REQUESTS = Counter(
    "mindrouter_extract_requests_total",
    "Extraction requests by model, backend implementation and outcome",
    ["model", "backend", "status"],
)
EXTRACT_FIELDS = Counter(
    "mindrouter_extract_fields_total",
    "Fields extracted by model and field type",
    ["model", "type"],
)
EXTRACT_LATENCY = Histogram(
    "mindrouter_extract_latency_seconds",
    "End-to-end latency of an extraction request (all fields)",
    ["model"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120),
)
EXTRACT_TOKENS = Counter(
    "mindrouter_extract_tokens_total",
    "Input and output tokens of extraction requests",
    ["model", "type"],
)
EXTRACT_FALLBACKS = Counter(
    "mindrouter_extract_fallbacks_total",
    "Extraction requests answered by the configured fallback instead of the requested model",
    ["requested", "answered_by"],
)

# The same header /v1/systemone sets, so one client helper reads both APIs.
REQUEST_ID_HEADER = "x-typesafe-request-id"

# A model that answers one of these is "not working" for this request: the
# configured fallback (extract.fallbacks) takes over. 4xx are the caller's.
_FALLBACK_STATUSES = frozenset({500, 502, 503, 504})
# Of those, the ones that count against a monitored server's circuit breaker.
# 503 is "busy", which is load, not sickness.
_SICK_STATUSES = frozenset({500, 502, 504})
# The ones after which another copy of the same model is tried. Not 504: a
# request that outran the timeout on one copy would on the next (the chat
# path's rule), and the caller has already waited that long.
_FAILOVER_STATUSES = frozenset({500, 502, 503})


@dataclass
class _Target:
    """One extraction model that could answer the request, checked and ready:
    its setting and how to reach it (scheduled copies, or one server dialed
    directly)."""

    name: str                       # the name it goes by in the settings (and in the reply)
    upstream: Any
    servers: ServerPlan


class _Unavailable(Exception):
    """The model cannot take a request right now (known before any work)."""

    def __init__(self, status_code: int, detail: str, headers: Optional[dict] = None, reason: str = "unavailable"):
        super().__init__(detail)
        self.status_code, self.detail, self.headers, self.reason = status_code, detail, headers, reason


class _AttemptFailed(Exception):
    """A model was tried and failed; ``error`` is the HTTP error to send."""

    def __init__(self, error: HTTPException, retryable: bool = False, reason: str = "failed"):
        super().__init__(reason)
        self.error, self.retryable, self.reason = error, retryable, reason


def _invalid(loc: list, msg: str, kind: str = "value_error") -> HTTPException:
    """A 422 in FastAPI's shape (the one /v1/systemone uses)."""
    return HTTPException(
        status.HTTP_422_UNPROCESSABLE_ENTITY, detail=[{"loc": ["body", *loc], "msg": msg, "type": kind}]
    )


async def _report(report, backend_id: int) -> None:
    """Tell the registry how a live request to a monitored server went."""
    try:
        await report(backend_id)
    except Exception:
        logger.warning("extract_circuit_report_failed", backend_id=backend_id)


async def _prepare(name: str, *, wire: ExtractWire, cfg: dict, requested, registry, db) -> _Target:
    """Check that ``name`` can answer this request. Raises HTTPException(422)
    when the request does not fit the model, _Unavailable when it is down."""
    upstream = cfg["upstreams"].get(name)
    if upstream is None:
        offered = [*LATEST_ALIASES, *cfg["upstreams"]]
        raise _invalid(
            ["model"],
            f"model '{str(requested)[:100]}' is not available for extraction here; use one of: {', '.join(offered)}",
        )
    if wire.images and not upstream.images:
        raise _invalid(["images"], f"model '{name}' does not accept images")
    if wire.documents and not upstream.documents:
        raise _invalid(["documents"], f"model '{name}' does not accept documents")
    try:
        servers = await registry.upstream_plan("extract", upstream.servers, db)
    except Exception as e:
        # Monitoring is an optimisation: dial as if unregistered rather than fail.
        logger.warning("extract_server_lookup_failed", model=name, error_type=type(e).__name__)
        servers = ServerPlan.unregistered(upstream.servers)
    if not servers.usable:
        raise _Unavailable(
            status.HTTP_503_SERVICE_UNAVAILABLE, f"model '{name}' is unavailable ({servers.reason})",
            {"Retry-After": "15"}, reason=servers.reason,
        )
    return _Target(name=name, upstream=upstream, servers=servers)


async def _prepare_fallback(name: str, **ctx) -> Optional[_Target]:
    """The configured alternative for ``name``, ready to call, or None."""
    alternative = ctx["cfg"].get("fallbacks", {}).get(name)
    if not alternative:
        return None
    try:
        return await _prepare(alternative, **ctx)
    except (HTTPException, _Unavailable):
        return None
    except Exception as e:
        logger.warning("extract_fallback_unusable", model=alternative, error_type=type(e).__name__)
        return None


def _shape(wire: ExtractWire, requested) -> dict[str, Any]:
    """What the audit row may say about a request: its shape, never its text,
    field names or media."""
    return {
        "fields": len(wire.fields),
        "types": sorted({spec.get("type") for spec in wire.fields.values()}),
        "state_chars": len(wire.state),
        "images": len(wire.images),
        "documents": len(wire.documents),
        "options": sorted(k for k, v in (wire.options or {}).items() if v),
        "model_requested": requested,
    }


def _origin(request: Request) -> dict[str, Any]:
    """Where the request came from, for the audit row (as every route records it)."""
    return {"client_ip": get_client_ip(request),
            "user_agent": request.headers.get("user-agent")}


@router.get("/v1/extract/models")
@router.get("/v1/systemone/extract/models")
async def extract_models(
    db: AsyncSession = Depends(get_async_db),
    auth: tuple[User, ApiKey] = Depends(authenticate_request),
):
    """The extraction models a caller may name, with what each accepts."""
    cfg = await get_extract_config(db)
    if not cfg["enabled"]:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="The extraction API is not enabled on this server")
    return {
        "default_model": cfg["default_model"],
        "models": [
            {"name": name, "default": name == cfg["default_model"], "images": up.images,
             "documents": up.documents, "max_state_chars": cfg["max_state_chars"], "max_fields": cfg["max_fields"]}
            for name, up in sorted(cfg["upstreams"].items())
        ],
    }


@router.post("/v1/systemone/extract")
@router.post("/v1/extract")
async def extract(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_async_db),
    auth: tuple[User, ApiKey] = Depends(authenticate_request),
):
    user, api_key = auth
    endpoint = request.url.path

    try:
        body = await request.json()
    except Exception:
        raise _invalid([], "Request body is not valid JSON", "json_invalid") from None

    request_id = f"ext-{uuid.uuid4().hex[:24]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    cfg = await get_extract_config(db)
    if not cfg["enabled"]:
        # 404, not 503: a client that retries 5xx should not retry a feature that is off.
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="The extraction API is not enabled on this server")
    try:
        wire = validate_extract(body, max_state_chars=cfg["max_state_chars"], max_fields=cfg["max_fields"])
        # A PDF longer than the model reads: refused here, with what to do instead.
        await check_pdf_pages(wire, cfg["max_state_chars"])
    except SystemOneValidationError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=e.detail) from None

    requested = wire.model
    name = resolve_name(requested, cfg)
    registry = get_registry()
    ctx = {"wire": wire, "cfg": cfg, "requested": requested, "registry": registry, "db": db}
    request_started = time.perf_counter()
    shape = _shape(wire, requested)

    fallback: dict | None = None
    try:
        target = await _prepare(name, **ctx)
    except _Unavailable as unavailable:
        # Known to be down before any work is done: go straight to the alternative.
        target = await _prepare_fallback(name, **ctx)
        down = HTTPException(unavailable.status_code, detail=unavailable.detail, headers=unavailable.headers)
        if target is None:
            raise down from None
        fallback = {"requested": name, "reason": unavailable.reason}

    # Quota + RPM BEFORE any GPU work, and before PDFs are parsed for DLP.
    try:
        await _check_quota(db, user, api_key, model=target.name)
    except LimitExceeded as e:
        if fallback and e.rate_limit["exceeded"] == "model":
            # Only the alternative is full. Report what is wrong with the model
            # that was asked for, as when it fails while answering (below).
            raise down from None
        raise
    backend = get_extract_backend()
    # The audit log keeps the caller's original request (and below, the original
    # answer) under the same policy as LLM requests (AUDIT_LOG_PROMPTS/RESPONSES).
    audit_record = systemone_audit.LazyRecord("extract", body)

    # --- DLP on the caller's own text (state, field text, PDF text layer) ---
    # Images and PDF pages reach the model as pictures, which cannot be masked.
    # So whenever media are present, the values extracted from them are scanned
    # (and masked) too, after the answer.
    media = bool(wire.images or wire.documents)
    dlp_on = await systemone_dlp.dlp_enabled(db)
    input_text, redactions, segments = "", [], []
    upstream_state, upstream_fields = wire.state, wire.fields
    if dlp_on:
        pdf_text, pdf_unreadable = (
            (await systemone_dlp.pdf_text(wire.document_bytes)) if wire.document_bytes else ("", 0))
        input_text = systemone_dlp.scan_text([wire.state, *field_text(wire.fields), pdf_text])
        if wire.images or pdf_unreadable:
            shape["dlp_unscanned_media"] = len(wire.images) + pdf_unreadable
        screening = await systemone_dlp.screen(db, input_text)
        if screening is not None and screening.block is not None:
            await _record_blocked(db, user, api_key, request, endpoint, target.name, shape, screening.block,
                                  where="input", alert_text=input_text, messages=await audit_record.get())
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                                detail=systemone_dlp.blocked_detail(screening.block, ["state"]))
        redactions = screening.redactions if screening is not None else []
    if redactions:
        upstream_state, segments = systemone_dlp.redact_with_map(wire.state, redactions)
        upstream_fields = redact_fields(wire.fields, lambda text: systemone_dlp.redact_with_map(text, redactions)[0])
        shape["dlp"] = "redacted"
    payload = wire.payload(state=upstream_state, fields=upstream_fields)
    field_names = list(wire.fields)

    async def attempt(target: _Target, fallback: dict | None):
        db_request = await crud.create_request(
            db=db,
            user_id=user.id,
            api_key_id=api_key.id,
            endpoint=endpoint,
            model=target.name,
            modality=Modality.EXTRACT,
            messages=await audit_record.get(),
            parameters={
                "backend": backend.name, **shape,
                **({"fallback_from": fallback["requested"], "fallback_reason": fallback["reason"]} if fallback else {}),
            },
            **_origin(request),
        )
        # Commit the audit row BEFORE dialing out (the 2.9.81 lock-order rule).
        # A scheduled request's row stays QUEUED until a copy is free.
        direct = target.servers.direct
        if direct is not None:
            await crud.update_request_started(db, db_request.id, backend_id=direct.monitor_id)
        await db.commit()
        try:
            if direct is not None:
                monitor_id = direct.monitor_id
                answered = await dial(target, direct.url, direct.api_key, monitor_id, cfg["backend_concurrency"])
            else:
                answered, monitor_id = await scheduled(target, db_request)
        except SystemOneValidationError as e:
            await _record_failure(db, db_request.id, e.audit_message, "422")
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
            raise _AttemptFailed(HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, detail=e.detail)) from None
        except ExtractBackendError as e:
            await _record_failure(db, db_request.id, str(e), str(e.status_code))
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
            logger.warning("extract_request_failed", model=target.name, status=e.status_code, error=str(e),
                           fields=len(field_names))
            headers = {"Retry-After": "2"} if e.status_code == 503 else None
            raise _AttemptFailed(HTTPException(e.status_code, detail=str(e), headers=headers),
                                 retryable=e.status_code in _FALLBACK_STATUSES, reason=str(e)[:160]) from e
        except asyncio.CancelledError:
            # The client went away. Nothing sweeps a row left in PROCESSING.
            await asyncio.shield(_record_failure(db, db_request.id, "cancelled before the model answered", "499"))
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
            raise
        except Exception as e:
            logger.error("extract_request_crashed", model=target.name, error_type=type(e).__name__)
            await _record_failure(db, db_request.id, f"internal error: {type(e).__name__}", "500")
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
            raise _AttemptFailed(
                HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail="extraction request failed")) from None
        return db_request, answered, monitor_id

    async def dial(target: _Target, url: str, api_key, monitor_id: int | None, concurrency: int | None):
        """One call to one copy of the model, reported to its circuit breaker
        when it is registered. ``concurrency`` None: a scheduler slot is held."""
        upstream = target.upstream
        if (url, api_key) != (upstream.url, upstream.api_key):
            upstream = dataclasses.replace(upstream, url=url, api_key=api_key)
        try:
            answered = await backend.extract(upstream, payload, field_names, concurrency=concurrency)
        except ExtractBackendError as e:
            if monitor_id is not None and e.status_code in _SICK_STATUSES:
                await _report(registry.report_live_failure, monitor_id)
            raise
        if monitor_id is not None:
            await _report(registry.report_live_success, monitor_id)
        return answered

    async def scheduled(target: _Target, db_request):
        """The request through the scheduler to the model's registered copies:
        fair share, the least busy copy, each copy's max_concurrent across the
        fleet, and failover to another copy (core/scheduler/upstream_dispatch.py).
        Returns (answer, backend id of the copy that gave it)."""
        async def started(claim):
            await crud.update_request_started(db, db_request.id, backend_id=claim.replica.backend_id)
            await db.commit()

        dispatch = UpstreamDispatch(
            model=job_model("extract", target.name), modality=JobModality.EXTRACT,
            replicas=target.servers.scheduled, user=user, api_key_id=api_key.id,
            request_uuid=db_request.request_uuid, estimated_tokens=estimate_tokens(upstream_state),
            registry=registry,
        )
        try:
            answered, claim = await run_on_replicas(
                dispatch,
                lambda replica: dial(target, replica.url, replica.api_key, replica.backend_id, None),
                max_wait=target.upstream.timeout,
                failover=lambda e: isinstance(e, ExtractBackendError) and e.status_code in _FAILOVER_STATUSES,
                tokens=lambda a: a.billable_input + a.output_tokens,
                on_claimed=started,
            )
        except ReplicasBusy:
            raise ExtractBackendError(f"extraction model '{target.name}' is busy", 503) from None
        except NoReplica as e:
            raise ExtractBackendError(f"extraction model '{target.name}' is unavailable ({e.reason})", 503) from None
        return answered, claim.replica.backend_id

    try:
        db_request, answered, monitor_id = await attempt(target, fallback)
    except _AttemptFailed as failed:
        alternative = await _prepare_fallback(name, **ctx) if failed.retryable and fallback is None else None
        if alternative is None:
            raise failed.error from None
        try:
            # Already counted, but the alternative may have a limit of its own.
            await enforce_model_rpm(user, alternative.name)
        except HTTPException:
            raise failed.error from None
        fallback = {"requested": name, "reason": failed.reason}
        target = alternative
        try:
            db_request, answered, monitor_id = await attempt(target, fallback)
        except _AttemptFailed as failed_again:
            raise failed_again.error from None
    if fallback:
        EXTRACT_FALLBACKS.labels(fallback["requested"], target.name).inc()
        logger.warning("extract_fallback", requested=fallback["requested"], answered_by=target.name,
                       reason=fallback["reason"])

    # From here until the completion is committed the row is PROCESSING; a
    # cancellation (the client left during the output scan) must close it.
    recorded = False
    try:
        answers = answered.answers
        mapper = systemone_dlp.offset_mapper(segments) if segments else None
        if mapper is not None:
            # Spans point into the redacted text the model saw; give the caller's own offsets.
            answers = {fname: remap_spans(answer, mapper) for fname, answer in answers.items()}
        # The audit log keeps the model's ORIGINAL answer (before any DLP masking),
        # as chat keeps the original response. Serialized now, so nothing below
        # can change it; None when the audit policy does not keep responses.
        audit_content = systemone_audit.response_text({
            "model": target.name, "upstream_model": answered.upstream_model,
            "answers": answers if cfg["diagnostics"] else {f: strip_diagnostics(a) for f, a in answers.items()},
            "truncated": answered.truncated, "usage": dict(answered.usage),
        })
        dlp_meta: dict[str, Any] | None = (
            {"action": "redacted", "categories": sorted({c for _, c in redactions})} if redactions else None
        )
        if redactions and media:
            # A value read from a picture that matches a finding in the text is masked too.
            answers = systemone_dlp.redact_answers(answers, redactions)

        # --- DLP on the output, standing in for the pictures the scanners cannot read ---
        output_text = systemone_dlp.answer_text(answers) if dlp_on and media else ""
        if output_text:
            output_screening = await systemone_dlp.screen(db, output_text)
            if output_screening is not None and output_screening.block is not None:
                block = systemone_dlp.as_response_block(output_screening.block)
                # The model has answered; like a blocked chat response, it is recorded
                # as failed and not charged.
                await _record_failure(
                    db, db_request.id,
                    f"Response blocked by DLP policy ({block.severity}): {', '.join(block.categories)}", "422")
                recorded = True
                await _store_response_apart(db, db_request.id, audit_content, "dlp_blocked")
                await systemone_dlp.queue_alert(db, db_request.id, systemone_dlp.scan_text([input_text, output_text]))
                EXTRACT_REQUESTS.labels(target.name, backend.name, "blocked").inc()
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                                    detail=systemone_dlp.blocked_detail(
                                        block, ["images"] if wire.images else ["documents"]))
            if output_screening is not None and output_screening.redactions:
                answers = systemone_dlp.redact_answers(answers, output_screening.redactions)
                categories = set(dlp_meta["categories"]) if dlp_meta else set()
                categories |= {c for _, c in output_screening.redactions}
                dlp_meta = {"action": "redacted", "categories": sorted(categories)}

        state_text = answered.state_text
        if state_text is not None and mapper is not None:
            # ``state_text`` is the (redacted) text the model read; spans now point into
            # the caller's original state, so give that back, or as much of it as was read.
            if state_text == upstream_state:
                state_text = wire.state
            elif upstream_state.startswith(state_text) and mapper(len(state_text)) is not None:
                state_text = wire.state[:mapper(len(state_text))]
            else:
                state_text = None

        if not cfg["diagnostics"]:
            answers = {fname: strip_diagnostics(answer) for fname, answer in answers.items()}
        latency_ms = int((time.perf_counter() - request_started) * 1000)
        usage = dict(answered.usage)
        usage.setdefault("input_tokens", 0)
        usage.setdefault("output_tokens", 0)
        payload_out: dict[str, Any] = {
            "model": target.name,
            "answers": answers,
            "truncated": answered.truncated,
            "usage": usage,
        }
        if state_text is not None:
            payload_out["state_text"] = state_text
        payload_out["id"] = request_id
        metadata: dict[str, Any] = {"backend": backend.name, "upstream_model": answered.upstream_model,
                                    "seconds": round(latency_ms / 1000.0, 3)}
        if fallback:
            metadata["fallback"] = dict(fallback)
        if dlp_meta:
            metadata["dlp"] = dlp_meta
        payload_out["metadata"] = metadata

        # MindRouter's usual rule: input and output tokens, with what the server read
        # from its prefix cache charged once (the state and images, not once per
        # field task). The audit row records everything it processed.
        token_cost = answered.billable_input + answered.output_tokens
        try:
            await crud.update_request_completed(
                db, db_request.id,
                prompt_tokens=answered.input_tokens,
                completion_tokens=answered.output_tokens,
                tokens_estimated=False,
                backend_id=monitor_id,
            )
            await crud.update_quota_usage(db, user.id, token_cost)
            # The responses row, as chat writes one per completion.
            await crud.create_response(db, db_request.id, content=audit_content, finish_reason="stop")
            await db.commit()
            recorded = True
        except Exception as e:
            logger.error("extract_completion_failed", model=target.name, error_type=type(e).__name__)
            await _record_failure(db, db_request.id, f"internal error: {type(e).__name__}", "500")
            recorded = True
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, detail="extraction request failed") from None
    except asyncio.CancelledError:
        if not recorded:
            await asyncio.shield(_record_failure(db, db_request.id, "cancelled before the answer was recorded", "499"))
            EXTRACT_REQUESTS.labels(target.name, backend.name, "error").inc()
        raise

    try:
        await crud.incr_quota_redis(user.id, token_cost)
    except Exception:
        logger.warning("extract_quota_redis_failed", user_id=user.id)
    await redis_client.incr_cluster_tokens(
        answered.input_tokens, answered.output_tokens, answered.input_tokens + answered.output_tokens)

    # The alert path sees what was scanned inline, plus the output it stood in for.
    if dlp_on:
        await systemone_dlp.queue_alert(db, db_request.id, systemone_dlp.scan_text([input_text, output_text]))

    EXTRACT_REQUESTS.labels(target.name, backend.name, "ok").inc()
    EXTRACT_LATENCY.labels(target.name).observe(latency_ms / 1000.0)
    EXTRACT_TOKENS.labels(target.name, "input").inc(answered.input_tokens)
    EXTRACT_TOKENS.labels(target.name, "output").inc(answered.output_tokens)
    for spec in wire.fields.values():
        EXTRACT_FIELDS.labels(target.name, str(spec.get("type"))).inc()
    logger.info(
        "extract_request",
        endpoint=endpoint, model=target.name, model_requested=requested, fields=len(field_names),
        input_tokens=answered.input_tokens, output_tokens=answered.output_tokens, charged_tokens=token_cost,
        latency_ms=latency_ms, truncated=answered.truncated, dlp=(dlp_meta or {}).get("action"),
    )
    response.headers[REQUEST_ID_HEADER] = request_id
    return payload_out


async def _store_response_apart(db: AsyncSession, request_id: int, content: str | None, finish_reason: str) -> None:
    """The audit ``responses`` row for an answer that was not returned (blocked),
    in its own transaction. Never masks the error being reported."""
    try:
        await crud.create_response(db, request_id, content=content, finish_reason=finish_reason)
        await db.commit()
    except Exception as e:
        logger.warning("extract_audit_response_failed", request_id=request_id, error_type=type(e).__name__)
        try:
            await db.rollback()
        except Exception:
            pass


async def _record_blocked(db, user, api_key, request, endpoint, model, shape, block, *, where, alert_text,
                          messages=None) -> None:
    """Audit a request DLP refused before any model saw it (with the request
    itself when the audit policy keeps requests), and alert on it."""
    try:
        db_request = await crud.create_request(
            db=db, user_id=user.id, api_key_id=api_key.id, endpoint=endpoint, model=model,
            modality=Modality.EXTRACT, messages=messages,
            parameters={"backend": "dlp", **shape, "dlp": "blocked", "dlp_side": where},
            **_origin(request),
        )
        await crud.update_request_failed(
            db, db_request.id,
            error_message=f"Blocked by DLP policy ({block.severity}): {', '.join(block.categories)}",
            error_code="422",
        )
        await db.commit()
    except Exception as e:
        logger.warning("extract_dlp_block_audit_failed", error_type=type(e).__name__)
        return
    EXTRACT_REQUESTS.labels(model, "dlp", "blocked").inc()
    await systemone_dlp.queue_alert(db, db_request.id, alert_text)


async def _record_failure(db: AsyncSession, request_id: int, message: str, code: str) -> None:
    """Mark the audit row failed. Never masks the error being reported."""
    try:
        await db.rollback()
        await crud.update_request_failed(db, request_id, message, error_code=code)
        await db.commit()
    except Exception:
        logger.exception("extract_failure_record_failed", request_id=request_id)
