############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# health.py: Health check and Prometheus metrics endpoints
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Health check and metrics endpoints."""

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from fastapi import APIRouter, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from sqlalchemy import and_, func, select, text

from backend.app.core import redis_client
from backend.app.core.scheduler.policy import get_scheduler
from backend.app.core.telemetry.registry import get_registry
from backend.app.db.models import MODELLESS_ENGINES, BackendEngine, Request as DBRequest, RequestStatus
from backend.app.db.schema_version import check_schema
from backend.app.db.session import AsyncSessionLocal
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

router = APIRouter(tags=["health"])

# Prometheus metrics
REQUEST_COUNT = Counter(
    "mindrouter_requests_total",
    "Total number of requests",
    ["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "mindrouter_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
)
QUEUE_SIZE = Gauge(
    "mindrouter_queue_size",
    "Current queue size",
)
ACTIVE_BACKENDS = Gauge(
    "mindrouter_active_backends",
    "Number of healthy backends",
)
TOKENS_PROCESSED = Counter(
    "mindrouter_tokens_total",
    "Total tokens processed",
    ["type"],  # prompt, completion
)
# Per-process values (each uvicorn worker has its own DLP queue) — a scrape
# reports whichever worker answered, same caveat as every gauge here.
DLP_QUEUE_SIZE = Gauge(
    "mindrouter_dlp_queue_size",
    "DLP scan queue depth in this worker process",
)
DLP_QUEUE_DROPPED = Gauge(
    "mindrouter_dlp_queue_dropped",
    "DLP scans dropped on queue overflow in this worker process (running total)",
)


@router.get("/healthz")
async def liveness_probe() -> Dict[str, str]:
    """
    Liveness probe - checks if the application is running.

    Returns 200 if the application is alive.
    """
    return {"status": "alive", "timestamp": datetime.now(timezone.utc).isoformat()}


# The last schema state /readyz logged, so a probe polled every few seconds
# logs a problem once per change instead of on every request.
_last_schema_state: str = "current"


@router.get("/readyz")
async def readiness_probe() -> Dict[str, Any]:
    """
    Readiness probe - checks if the application is ready to serve traffic.

    Checks:
    - Database connectivity
    - The database schema is at this release's migrations
    - At least one healthy backend available
    """
    global _last_schema_state
    checks = {
        "database": False,
        "schema": False,
        "backends": False,
    }

    # Check database
    #
    # The statement MUST be wrapped in text(): SQLAlchemy 2.0 rejects a bare
    # string with ArgumentError. Paired with the old `except Exception: pass`,
    # that made this check report False on EVERY request from the 2.0 migration
    # onward, so anything watching /readyz was dead weight — an 11-minute
    # production outage on 2026-09-18 went unnoticed. A failed check now says
    # why instead of discarding the reason.
    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
            checks["database"] = True
    except Exception as e:
        logger.warning("readyz_database_check_failed", error=str(e))

    # Check the schema revision (only worth asking a database that answered)
    if checks["database"]:
        try:
            schema = await check_schema()
            checks["schema"] = schema.ok
            if schema.state != _last_schema_state and not schema.ok:
                logger.warning(
                    "readyz_schema_check_failed",
                    state=schema.state,
                    database=list(schema.database),
                    expected=list(schema.expected),
                    error=schema.error,
                    note=schema.message(),
                )
            _last_schema_state = schema.state
        except Exception as e:
            logger.warning("readyz_schema_check_failed", error=str(e))

    # Check backends
    try:
        registry = get_registry()
        backends = await registry.get_healthy_backends()
        checks["backends"] = len(backends) > 0
    except Exception as e:
        logger.warning("readyz_backends_check_failed", error=str(e))

    all_ready = all(checks.values())

    return {
        "status": "ready" if all_ready else "not_ready",
        "checks": checks,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/metrics")
async def prometheus_metrics() -> Response:
    """
    Prometheus metrics endpoint.

    Returns metrics in Prometheus text format.
    """
    # In-process DLP gauges first — they cannot fail on a DB/registry outage,
    # which is exactly when the queue balloons and stale values would hide it.
    try:
        from backend.app.services.dlp_worker import (
            get_dlp_queue, get_queue_dropped_total,
        )
        DLP_QUEUE_SIZE.set(get_dlp_queue().qsize())
        DLP_QUEUE_DROPPED.set(get_queue_dropped_total())
    except Exception:
        pass

    # Each remote-state gauge fails independently so one outage does not
    # freeze the others at stale values.
    try:
        scheduler = get_scheduler()
        stats = await scheduler.get_stats()
        QUEUE_SIZE.set(stats["queue"]["total"])
    except Exception:
        pass

    try:
        registry = get_registry()
        backends = await registry.get_healthy_backends()
        ACTIVE_BACKENDS.set(len(backends))
    except Exception:
        pass

    # Generate metrics
    metrics = generate_latest()
    return Response(content=metrics, media_type=CONTENT_TYPE_LATEST)


@router.get("/status")
async def cluster_status() -> Dict[str, Any]:
    """
    Get cluster status summary.

    Returns high-level status information about the cluster.
    """
    settings = get_settings()

    # Get scheduler stats
    try:
        scheduler = get_scheduler()
        scheduler_stats = await scheduler.get_stats()
    except Exception:
        scheduler_stats = {"error": "unavailable"}

    # Get backend info
    try:
        registry = get_registry()
        all_backends = await registry.get_all_backends()
        healthy_backends = await registry.get_healthy_backends()
    except Exception:
        all_backends = []
        healthy_backends = []

    # Collect model names from healthy backends. This endpoint is
    # unauthenticated, so it publishes the same text-only catalog as
    # /v1/models — image, video and speech models are not advertised here
    # either (see models_api.CATALOG_MODALITIES).
    from backend.app.api.models_api import is_catalog_model

    models = set()
    for backend in healthy_backends:
        # Model-less engines (DLP) are fleet members for telemetry but serve no
        # inference models — keep them out of the public model catalog.
        if backend.engine in MODELLESS_ENGINES:
            continue
        try:
            backend_models = await registry.get_backend_models(backend.id)
            for m in backend_models:
                if is_catalog_model(m):
                    models.add(m.name)
        except Exception:
            pass

    # Active users in last 24 hours
    active_users = 0
    try:
        from backend.app.db.session import get_async_db
        from backend.app.db import crud
        async for db in get_async_db():
            active_users = await crud.get_active_user_count(db)
            break
    except Exception:
        pass

    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backends": {
            "total": len(all_backends),
            "healthy": len(healthy_backends),
        },
        "models": sorted(models),
        "queue": scheduler_stats.get("queue", {}),
        "queue_health": scheduler_stats.get("health", {}),
        "fair_share": {
            "total_users": scheduler_stats.get("fair_share", {}).get("total_users", 0),
        },
        "active_users": active_users,
    }


class _SingleFlightTTL:
    """Single-flight TTL cache guarding an expensive async producer (F40).

    The public /api/cluster/* endpoints are unauthenticated and polled by the
    landing page, so a burst of concurrent cache misses would otherwise
    dogpile the database with identical expensive aggregate queries.
    Concurrent misses collapse onto ONE producer call via a double-checked
    ``asyncio.Lock`` — the rest wait, then read the freshly populated value.

    The producer returns ``(value, cacheable)``. A result flagged
    ``cacheable=False`` (a DB-error fallback) is returned to the caller but
    NOT stored, so the next request retries instead of pinning a stale error
    for the whole TTL.
    """

    def __init__(self, ttl_seconds: float) -> None:
        self._ttl = ttl_seconds
        self._value: Any = None
        self._has_value = False
        self._expires = 0.0
        self._lock = asyncio.Lock()

    async def get(self, producer) -> Any:
        now = time.monotonic()
        if self._has_value and now < self._expires:
            return self._value
        async with self._lock:
            # Double-check: another waiter may have filled the cache.
            now = time.monotonic()
            if self._has_value and now < self._expires:
                return self._value
            value, cacheable = await producer()
            if cacheable:
                self._value = value
                self._has_value = True
                self._expires = now + self._ttl
            return value


_TOTAL_TOKENS_REDIS_KEY = "cluster:total_tokens"

# Per-worker fallback cache (used only when Redis is unavailable)
_total_tokens_fallback: Dict[str, Any] = {
    "value": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
}

# Single-flight caches collapse concurrent misses to one query (F40).
_total_tokens_cache = _SingleFlightTTL(5.0)
_throughput_cache = _SingleFlightTTL(2.0)


async def _produce_total_tokens() -> tuple[dict[str, Any], bool]:
    """Compute total tokens ever served; returns (value, cacheable)."""
    # Try live Redis counter first
    totals = await redis_client.get_cluster_tokens()
    if totals is not None:
        # Add the stats.token_offset for historical pre-DB usage
        try:
            from backend.app.db import crud
            async with AsyncSessionLocal() as db:
                offset = await crud.get_config_json(db, "stats.token_offset", 0)
            if offset:
                totals["total_tokens"] += int(offset)
        except Exception:
            pass
        _total_tokens_fallback["value"] = totals
        return totals, True

    # Counter not seeded — seed from DB (one-time on first startup)
    try:
        from backend.app.db import crud
        async with AsyncSessionLocal() as db:
            totals = await crud.get_global_token_total(db, include_offset=False)
        await redis_client.seed_cluster_tokens(
            totals["prompt_tokens"],
            totals["completion_tokens"],
            totals["total_tokens"],
        )
        # Re-read with offset
        async with AsyncSessionLocal() as db:
            offset = await crud.get_config_json(db, "stats.token_offset", 0)
        if offset:
            totals["total_tokens"] += int(offset)
    except Exception:
        # Don't cache the fallback — retry on the next request.
        return _total_tokens_fallback["value"], False

    _total_tokens_fallback["value"] = totals
    return totals, True


@router.get("/api/cluster/total-tokens")
async def cluster_total_tokens() -> Dict[str, Any]:
    """Public endpoint: total tokens ever served.

    Reads from a live Redis counter that is atomically incremented on
    every request completion.  Falls back to a DB scan only if the
    counter hasn't been seeded yet (first startup).
    """
    return await _total_tokens_cache.get(_produce_total_tokens)


_RANGE_SECONDS = {
    "hour": 3600, "day": 86400, "week": 604800,
    "month": 2592000, "year": 31536000,
}

# One single-flight cache per range (each keyed query is independently
# expensive; week/month/year scan millions of rows).
_trends_caches: Dict[str, _SingleFlightTTL] = {
    _range: _SingleFlightTTL(15.0) for _range in _RANGE_SECONDS
}


@router.get("/api/cluster/trends")
async def cluster_trends(range: str = "day") -> Dict[str, Any]:
    """Public endpoint: token and active-user trends over time."""
    if range not in _RANGE_SECONDS:
        range = "day"
    since = (datetime.now(timezone.utc) - timedelta(seconds=_RANGE_SECONDS[range])).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    async def _produce() -> tuple[dict[str, Any], bool]:
        try:
            from backend.app.db import crud
            async with AsyncSessionLocal() as db:
                tokens = await crud.get_token_trend(db, range)
                users = await crud.get_active_users_trend(db, range)
            return {"tokens": tokens, "users": users}, True
        except Exception:
            return {"tokens": [], "users": []}, False

    # Only the (expensive) query result is cached; the window timestamps are
    # recomputed each call so the response stays fresh.
    data = await _trends_caches[range].get(_produce)
    return {"tokens": data["tokens"], "users": data["users"], "range": range, "since": since, "now": now_str}


@router.get("/api/cluster/throughput")
async def cluster_throughput() -> Dict[str, Any]:
    """
    Public endpoint: cluster-wide token throughput.

    Returns tokens/second computed from completed requests in the last 10 seconds.
    """
    window_seconds = 10

    async def _produce() -> tuple[dict[str, int], bool]:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
        try:
            async with AsyncSessionLocal() as db:
                result = await db.execute(
                    select(
                        func.coalesce(func.sum(DBRequest.total_tokens), 0),
                        func.count(DBRequest.id),
                    ).where(
                        and_(
                            DBRequest.status == RequestStatus.COMPLETED,
                            DBRequest.completed_at >= cutoff,
                        )
                    )
                )
                row = result.one()
                return {"total_tokens": int(row[0]), "request_count": int(row[1])}, True
        except Exception:
            return {"total_tokens": 0, "request_count": 0}, False

    # Single-flight the DB aggregate; inflight/active-request reads below stay
    # live so the ticker keeps updating between cache fills.
    agg = await _throughput_cache.get(_produce)
    total_tokens = agg["total_tokens"]
    request_count = agg["request_count"]

    # Add inflight streaming tokens to the total
    inflight_tokens = await redis_client.get_inflight_tokens()
    combined_tokens = total_tokens + inflight_tokens
    tokens_per_second = round(combined_tokens / window_seconds, 1)

    # Get active request count from scheduler
    try:
        scheduler = get_scheduler()
        stats = await scheduler.get_stats()
        active_requests = stats.get("queue", {}).get("total", 0)
    except Exception:
        active_requests = 0

    return {
        "tokens_per_second": tokens_per_second,
        "requests_per_minute": request_count,
        "active_requests": active_requests,
        "total_tokens_last_10s": total_tokens,
        "inflight_tokens": inflight_tokens,
    }
