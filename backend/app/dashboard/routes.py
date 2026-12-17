############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# routes.py: Dashboard web routes and views
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Dashboard routes for MindRouter."""

import asyncio
import csv
import io
import json
import os
import re
import time
import zoneinfo
from urllib.parse import quote_plus
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Form, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from itsdangerous import URLSafeTimedSerializer

from backend.app.core.scheduler.policy import get_scheduler
from backend.app.core.telemetry.registry import get_registry
from backend.app.dashboard.azure_auth import azure_router
from backend.app.dashboard.sso import enabled_providers, sso_router
from backend.app.core.quota_budget import (
    budget_source,
    effective_token_budget,
    parse_budget_override,
)
from backend.app.db import crud, chat_crud
from backend.app.db.models import ApiKeyStatus, BackendEngine, DeviceLinkRequestStatus, Modality, PaidKeyRequestStatus, QuotaRequestStatus, ServiceKeyRequestStatus, UserRole
from backend.app.db.session import get_async_db, get_async_db_context
from backend.app.services.inference import InferenceService
from backend.app.logging_config import get_logger
from backend.app.security import generate_api_key, hash_password, verify_password
from backend.app.settings import get_settings

logger = get_logger(__name__)

# Strong-reference set for fire-and-forget background tasks.  asyncio
# keeps only weak references to tasks created via ``create_task`` (see
# https://docs.python.org/3/library/asyncio-task.html#asyncio.create_task),
# so without this set a long-running task like a manual retention cycle
# can be garbage-collected mid-execution and silently disappear.
_background_tasks: set = set()

dashboard_router = APIRouter(tags=["dashboard"])
dashboard_router.include_router(azure_router)
dashboard_router.include_router(sso_router)

# Setup templates
templates_path = os.path.join(os.path.dirname(__file__), "templates")
templates = Jinja2Templates(directory=templates_path)
templates.env.filters["fromjson"] = lambda s: json.loads(s) if s else []
def _mini_md(s: str) -> str:
    """Lightweight markdown: bold, bullets, URLs, paragraphs."""
    if not s:
        return ""
    import markupsafe
    lines = s.split("\n")
    parts = []
    in_list = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                parts.append("</ul>")
                in_list = False
            continue
        # Bullet points
        bullet = re.match(r'^[-*]\s+(.*)', stripped)
        if bullet:
            if not in_list:
                parts.append('<ul class="mb-1">')
                in_list = True
            content = markupsafe.escape(bullet.group(1))
            content = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', str(content))
            content = re.sub(r'(https?://[^\s<>)]+)', r'<a href="\1" target="_blank" rel="noopener">\1</a>', str(content))
            parts.append(f"<li>{content}</li>")
        else:
            if in_list:
                parts.append("</ul>")
                in_list = False
            content = markupsafe.escape(stripped)
            content = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', str(content))
            content = re.sub(r'(https?://[^\s<>)]+)', r'<a href="\1" target="_blank" rel="noopener">\1</a>', str(content))
            parts.append(f"<p class='mb-1'>{content}</p>")
    if in_list:
        parts.append("</ul>")
    return "".join(parts)

templates.env.filters["urlize"] = lambda s: re.sub(
    r'(https?://[^\s<>\)]+)',
    r'<a href="\1" target="_blank" rel="noopener">\1</a>',
    s or "",
)
templates.env.filters["mini_md"] = _mini_md
templates.env.globals["version"] = get_settings().app_version

# UI branding (org name, logos, accent colors) — resolved from an in-memory
# cache so every template can read it synchronously without threading a value
# through each route. See backend/app/services/branding.py.
from backend.app.services import branding as branding_service  # noqa: E402
templates.env.globals["branding"] = branding_service.get_branding
# base.html gates the Images nav link on image_access(user): the flag is
# tri-state, so a raw truthiness test hides the link from every inheriting
# user. Nav visibility only — the routes re-resolve against the database.
from backend.app.services import feature_access as _feature_access  # noqa: E402
templates.env.globals["image_access"] = _feature_access.image_access

# ---------------------------------------------------------------------------
# Timezone filter — converts UTC datetimes to the configured app timezone
# ---------------------------------------------------------------------------
_tz_cache = {"name": "America/Los_Angeles"}


def _refresh_tz_cache_sync(tz_name: str) -> None:
    """Update the cached timezone name (called after admin save)."""
    _tz_cache["name"] = tz_name


def localtime_filter(dt, fmt="%Y-%m-%d %H:%M"):
    """Convert a UTC datetime to the configured timezone and format it."""
    if dt is None:
        return ""
    tz_name = _tz_cache["name"]
    try:
        tz = zoneinfo.ZoneInfo(tz_name)
    except Exception:
        tz = zoneinfo.ZoneInfo("America/Los_Angeles")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=zoneinfo.ZoneInfo("UTC"))
    return dt.astimezone(tz).strftime(fmt)


templates.env.filters["localtime"] = localtime_filter


# Session management helpers using signed cookies
def _get_session_serializer() -> URLSafeTimedSerializer:
    """Get a timed serializer for session cookies."""
    settings = get_settings()
    return URLSafeTimedSerializer(settings.secret_key, salt="session")


# Re-exported: this module is where the rest of the dashboard has always
# imported it from, and the API layer now shares the same definition.
from backend.app.core.client_ip import get_client_ip  # noqa: E402,F401
from backend.app.core.sanitize import sanitize_admin_html  # noqa: E402


def get_session_user_id(request: Request) -> Optional[int]:
    """Get user ID from signed session cookie."""
    session_data = request.cookies.get("mindrouter_session")
    if session_data:
        try:
            serializer = _get_session_serializer()
            user_id = serializer.loads(session_data, max_age=86400 * 7)  # 7 days
            return int(user_id)
        except Exception:
            pass
    return None


def set_session_cookie(response: Response, user_id: int) -> None:
    """Set signed session cookie."""
    settings = get_settings()
    serializer = _get_session_serializer()
    signed_value = serializer.dumps(user_id)
    response.set_cookie(
        key="mindrouter_session",
        value=signed_value,
        httponly=settings.session_cookie_httponly,
        samesite=settings.session_cookie_samesite,
        secure=settings.session_cookie_secure,
        max_age=86400 * 7,  # 7 days
    )


def clear_session_cookie(response: Response) -> None:
    """Clear session cookie."""
    response.delete_cookie(key="mindrouter_session")


# ---------------------------------------------------------------------------
# Masquerade helpers
# ---------------------------------------------------------------------------

_MASQUERADE_COOKIE = "mindrouter_masquerade"


def _get_masquerade_serializer() -> URLSafeTimedSerializer:
    settings = get_settings()
    return URLSafeTimedSerializer(settings.secret_key, salt="masquerade")


def get_masquerade_user_id(request: Request) -> Optional[int]:
    """Return the masquerade target user ID from the signed cookie, or None."""
    cookie = request.cookies.get(_MASQUERADE_COOKIE)
    if cookie:
        try:
            ser = _get_masquerade_serializer()
            return int(ser.loads(cookie, max_age=86400))  # 24h expiry
        except Exception:
            pass
    return None


async def get_effective_user_id(request: Request, db: AsyncSession) -> Optional[int]:
    """Return the masquerade target if the real user is admin, else the real user.

    Only for read-only dashboard views — never for admin routes or actions.
    """
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return None
    masquerade_id = get_masquerade_user_id(request)
    if masquerade_id and masquerade_id != real_user_id:
        # Verify the real user is actually admin
        real_user = await crud.get_user_by_id(db, real_user_id)
        if real_user and real_user.group and real_user.group.has_admin_read:
            return masquerade_id
    return real_user_id


async def _admin_masquerade_context(request: Request, real_user: "User", db: AsyncSession) -> dict:
    """Return masquerade-aware context keys for admin templates.

    Returns dict with:
      - is_read_only: True when the effective user lacks is_admin
      - masquerade_user: the target User object if masquerading, else None
      - pending_requests_total: count of all pending requests (quota + service key)
    """
    # Count pending requests for sidebar badge (best-effort, don't break page on error)
    pending_total = 0
    try:
        pending_quota = await crud.count_pending_quota_requests(db)
        pending_service = await crud.count_pending_service_key_requests(db)
        pending_paid = await crud.count_pending_paid_key_requests(db)
        pending_total = pending_quota + pending_service + pending_paid
    except Exception:
        pass

    masquerade_id = get_masquerade_user_id(request)
    if masquerade_id and masquerade_id != real_user.id:
        target_user = await crud.get_user_by_id(db, masquerade_id)
        if target_user and target_user.group:
            return {
                "is_read_only": not target_user.group.is_admin,
                "masquerade_user": target_user,
                "pending_requests_total": pending_total,
            }
    return {
        "is_read_only": not real_user.group.is_admin,
        "masquerade_user": None,
        "pending_requests_total": pending_total,
    }


# Public Dashboard
@dashboard_router.get("/", response_class=HTMLResponse)
async def public_dashboard(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Public dashboard showing cluster status."""
    settings = get_settings()

    # Get cluster stats
    try:
        registry = get_registry()
        all_backends = await registry.get_all_backends()
        healthy_backends = await registry.get_healthy_backends()
    except Exception:
        all_backends = []
        healthy_backends = []

    # Get models. Same catalog filter as /status (which refreshes this list
    # client-side): image/video/voice models have their own surfaces and are
    # not presented as LLMs. Fails open on NULL modality.
    from backend.app.api.models_api import is_catalog_model

    models = set()
    for backend in healthy_backends:
        backend_models = await registry.get_backend_models(backend.id)
        for m in backend_models:
            if is_catalog_model(m):
                models.add(m.name)

    # Get scheduler stats
    try:
        scheduler = get_scheduler()
        scheduler_stats = await scheduler.get_stats()
        queue_size = scheduler_stats.get("queue", {}).get("total", 0)
    except Exception:
        queue_size = 0

    # Active users in last 24 hours
    try:
        active_users = await crud.get_active_user_count(db)
    except Exception:
        active_users = 0

    # Total tokens ever served — use live Redis counter
    total_tokens = 0
    try:
        from backend.app.core import redis_client
        totals = await redis_client.get_cluster_tokens()
        if totals:
            total_tokens = totals["total_tokens"]
            offset = await crud.get_config_json(db, "stats.token_offset", 0)
            if offset:
                total_tokens += int(offset)
        else:
            global_tokens = await crud.get_global_token_total(db)
            total_tokens = global_tokens["total_tokens"]
    except Exception:
        total_tokens = 0

    # Look up user for navbar rendering
    user_id = get_session_user_id(request)
    user = None
    if user_id:
        user = await crud.get_user_by_id(db, user_id)

    return templates.TemplateResponse(
        "public/index.html",
        {
            "request": request,
            "app_name": settings.app_name,
            "total_backends": len(all_backends),
            "healthy_backends": len(healthy_backends),
            "models": sorted(models),
            "queue_size": queue_size,
            "active_users": active_users,
            "total_tokens": total_tokens,
            "user": user,
            "user_id": user_id,
        },
    )


@dashboard_router.get("/documentation", response_class=HTMLResponse)
async def documentation(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Public documentation page."""
    user_id = get_session_user_id(request)
    user = None
    if user_id:
        user = await crud.get_user_by_id(db, user_id)

    return templates.TemplateResponse(
        "public/documentation.html",
        {"request": request, "user": user},
    )


@dashboard_router.get("/models", response_class=HTMLResponse)
async def models_catalog(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Public models catalog page."""
    user_id = get_session_user_id(request)
    user = None
    if user_id:
        user = await crud.get_user_by_id(db, user_id)

    registry = get_registry()
    backends = await registry.get_healthy_backends()

    # Same modality filter as the API catalogs (/v1/models etc., 2.9.10):
    # image/video/voice models are browsable on their own surfaces, not here,
    # where picking one for chat gives a confusing failure. Fails open on
    # NULL modality so a discovery gap never hides a working chat model.
    from backend.app.api.models_api import is_catalog_model

    model_data: dict = {}
    for backend in backends:
        backend_models = await registry.get_backend_models(backend.id)
        for model in backend_models:
            if not is_catalog_model(model):
                continue
            if model.name not in model_data:
                model_data[model.name] = {
                    "capabilities": {
                        "multimodal": False,
                        "embeddings": False,
                        "structured_output": True,
                        "thinking": False,
                        "tools": False,
                    },
                    "context_length": None,
                    "model_max_context": None,
                    "parameter_count": None,
                    "quantization": None,
                    "family": None,
                    "description": None,
                    "model_url": None,
                    "huggingface_url": None,
                    "modality": None,
                    "model_format": None,
                    "embedding_length": None,
                    "engines": set(),
                    "backend_count": 0,
                }

            md = model_data[model.name]
            md["backend_count"] += 1
            md["engines"].add(backend.engine.value)

            if model.supports_multimodal:
                md["capabilities"]["multimodal"] = True
            if model.supports_thinking:
                md["capabilities"]["thinking"] = True
            if model.supports_tools:
                md["capabilities"]["tools"] = True
            if "embed" in model.name.lower():
                md["capabilities"]["embeddings"] = True

            if model.context_length is not None:
                cur = md["context_length"]
                if cur is None or model.context_length > cur:
                    md["context_length"] = model.context_length

            if model.model_max_context is not None:
                cur = md["model_max_context"]
                if cur is None or model.model_max_context > cur:
                    md["model_max_context"] = model.model_max_context

            if model.parameter_count and not md["parameter_count"]:
                md["parameter_count"] = model.parameter_count
            if model.quantization and not md["quantization"]:
                md["quantization"] = model.quantization
            if model.family and not md["family"]:
                md["family"] = model.family
            if model.description and not md["description"]:
                md["description"] = model.description
            if model.model_url and not md["model_url"]:
                md["model_url"] = model.model_url
            if model.huggingface_url and not md["huggingface_url"]:
                md["huggingface_url"] = model.huggingface_url
            if model.modality and not md["modality"]:
                md["modality"] = model.modality.value
            if model.model_format and not md["model_format"]:
                md["model_format"] = model.model_format
            if model.embedding_length and not md["embedding_length"]:
                md["embedding_length"] = model.embedding_length

    # Build list for JSON serialization
    models_list = []
    for name, data in sorted(model_data.items()):
        modality = data["modality"] or "chat"
        if modality == "embedding":
            category = "Embedding"
        elif modality == "reranking":
            category = "Reranking"
        else:
            category = "LLM"
        models_list.append({
            "name": name,
            "family": data["family"],
            "description": data["description"],
            "model_url": data["model_url"],
            "huggingface_url": data["huggingface_url"],
            "category": category,
            "engines": sorted(data["engines"]),
            "capabilities": data["capabilities"],
            "context_length": data["context_length"],
            "model_max_context": data["model_max_context"],
            "parameter_count": data["parameter_count"],
            "quantization": data["quantization"],
            "model_format": data["model_format"],
            "embedding_length": data["embedding_length"],
            "backend_count": data["backend_count"],
        })

    # Append model aliases
    aliases = await crud.get_all_model_aliases(db)
    for alias in aliases:
        target = model_data.get(alias.target_model)
        if target:
            models_list.append({
                "name": alias.alias_name,
                "family": target["family"],
                "description": alias.description or f"Alias for {alias.target_model}",
                "model_url": target["model_url"],
                "huggingface_url": target["huggingface_url"],
                "category": "Alias",
                "engines": sorted(target["engines"]),
                "capabilities": target["capabilities"],
                "context_length": target["context_length"],
                "model_max_context": target["model_max_context"],
                "parameter_count": target["parameter_count"],
                "quantization": target["quantization"],
                "model_format": target["model_format"],
                "embedding_length": target["embedding_length"],
                "backend_count": target["backend_count"],
                "is_alias": True,
                "alias_target": alias.target_model,
            })

    # Token usage for popularity chart — read from Redis cache only.
    # The background _cache_warm_loop populates this every 30 min.
    # Never block on a DB scan here; if cache is empty, show no chart.
    token_totals = []
    try:
        from backend.app.core import redis_client
        import json as _json
        if redis_client.is_available() and redis_client._redis:
            cached = await redis_client._redis.get("cache:model_token_totals")
            if cached:
                token_totals = _json.loads(cached)
    except Exception:
        token_totals = []

    # The cache is unfiltered usage data (top 50 across every modality — see
    # _warm_page_caches); narrow it to the models the grid shows, then take
    # the top 15 so filtered-out rows backfill instead of leaving holes.
    # Casefold both sides: Request.model keeps client-sent casing and MariaDB
    # groups it case-insensitively, so a usage row's name can differ in case
    # from the registry name it belongs to.
    visible_names = {m["name"].casefold() for m in models_list}
    token_totals = [
        t for t in token_totals
        if (t.get("model") or "").casefold() in visible_names
    ][:15]

    return templates.TemplateResponse(
        "public/models.html",
        {
            "request": request,
            "user": user,
            "models_json": json.dumps(models_list),
            "token_totals_json": json.dumps(token_totals),
        },
    )


# ---------------------------------------------------------------------------
# Login brute-force throttle + timing-uniform credential check
# ---------------------------------------------------------------------------

# Per (username, client-IP) sliding-window attempt tracker. In-memory and
# per-worker: a lightweight guard against password guessing that never locks
# an account out permanently (the window self-expires). Bounded by pruning
# stale windows on each check so the dict cannot grow without limit.
_login_attempts: dict = {}
_LOGIN_ATTEMPTS_MAX_ENTRIES = 10000

# Lazily-built dummy Argon2 hash. Verifying an attacker-supplied password
# against this (via the same to_thread path) when the account is absent or
# SSO-only keeps failed-login timing uniform, closing the enumeration oracle.
_dummy_password_hash: Optional[str] = None


def _get_dummy_password_hash() -> str:
    """Return a cached valid Argon2 hash for timing-equalized dummy verifies."""
    global _dummy_password_hash
    if _dummy_password_hash is None:
        _dummy_password_hash = hash_password("mindrouter-timing-equalizer")
    return _dummy_password_hash


def _login_throttle_check_and_record(key: str) -> bool:
    """Record an attempt for ``key`` and return True if the caller is over limit.

    Uses a sliding window of ``login_attempt_window_seconds`` allowing up to
    ``login_max_attempts_per_window`` attempts. Prunes expired windows so the
    tracker stays bounded.
    """
    settings = get_settings()
    max_attempts = getattr(settings, "login_max_attempts_per_window", 15)
    window = getattr(settings, "login_attempt_window_seconds", 300)
    now = time.monotonic()
    cutoff = now - window

    # Prune this key, and opportunistically bound total size.
    stamps = [t for t in _login_attempts.get(key, ()) if t > cutoff]
    if len(_login_attempts) > _LOGIN_ATTEMPTS_MAX_ENTRIES:
        for k in list(_login_attempts.keys()):
            kept = [t for t in _login_attempts[k] if t > cutoff]
            if kept:
                _login_attempts[k] = kept
            else:
                _login_attempts.pop(k, None)

    if len(stamps) >= max_attempts:
        _login_attempts[key] = stamps  # already at/over limit; don't grow further
        return True

    stamps.append(now)
    _login_attempts[key] = stamps
    return False


async def _verify_password_offloaded(password: str, password_hash: str) -> bool:
    """Run the CPU/memory-heavy Argon2 verify off the event loop."""
    return await asyncio.to_thread(verify_password, password, password_hash)


async def _log_auth_event(
    user_id: Optional[int],
    action: str,
    request: Request,
    detail: Optional[str] = None,
    entity_id: Optional[str] = None,
) -> None:
    """Record an authentication event to the admin audit log.

    Isolated on its own session so it commits independently of the request
    flow, and guarded so an audit failure can never block authentication.
    Never pass secret material (passwords, key values) in ``detail``.
    """
    try:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db,
                user_id=user_id,
                action=action,
                entity_type="auth",
                entity_id=entity_id,
                ip_address=get_client_ip(request),
                detail=detail,
            )
            await audit_db.commit()
    except Exception:
        logger.warning("auth_audit_log_failed", action=action, exc_info=True)


# Authentication
def _login_page(request: Request, error: Optional[str] = None):
    """Render the login page with the enabled SSO providers."""
    providers = enabled_providers(org_name=branding_service.get_branding().get("org_name"))
    return templates.TemplateResponse(
        "public/login.html",
        {
            "request": request,
            "error": error,
            "sso_providers": providers,
            "sso_enabled": bool(providers),
        },
    )


@dashboard_router.get("/login", response_class=HTMLResponse)
async def login_form(request: Request, error: Optional[str] = None):
    """Display login form."""
    return _login_page(request, error)


@dashboard_router.post("/login")
async def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Handle login."""
    # Generic message reused for every credential-rejection path so absent /
    # SSO-only / bad-password accounts are indistinguishable (F32). The
    # single sign-on (SSO) hint is shown ALWAYS (org-agnostic, not tied to any
    # one account type), so it aids SSO-only users without leaking which
    # accounts exist or are SSO-only.
    generic_error = (
        "Invalid username or password. If your account uses single sign-on "
        "(SSO), use the SSO button above."
    )

    # Brute-force throttle keyed on (username, client IP). Self-expiring
    # window; never a permanent lockout.
    throttle_key = f"{(username or '').strip().lower()}|{get_client_ip(request)}"
    if _login_throttle_check_and_record(throttle_key):
        await _log_auth_event(None, "auth.login_failure", request, detail="throttled")
        resp = _login_page(
            request,
            "Too many login attempts. Please wait a few minutes and try again.",
        )
        resp.status_code = status.HTTP_429_TOO_MANY_REQUESTS
        return resp

    user = await crud.get_user_by_username(db, username)

    # Always run one Argon2 verify off the event loop — against the real hash
    # when a usable local password exists, otherwise against a dummy hash — so
    # absent and SSO-only accounts cost the same as a present one (no timing
    # oracle, no event-loop stall from the 64MB hash).
    if user is not None and user.password_hash is not None:
        password_ok = await _verify_password_offloaded(password, user.password_hash)
    else:
        await _verify_password_offloaded(password, _get_dummy_password_hash())
        password_ok = False

    if not password_ok:
        await _log_auth_event(
            user.id if user is not None else None,
            "auth.login_failure",
            request,
            detail=f"username={username}",
        )
        return _login_page(request, generic_error)

    if not user.is_active:
        # Only reachable after a correct password, so this is not an
        # enumeration oracle.
        await _log_auth_event(user.id, "auth.login_failure", request, detail="inactive")
        return _login_page(request, "Account is inactive")

    # Update last login. A password sign-in is always a direct one.
    user.last_login_at = datetime.now(timezone.utc)
    user.last_direct_login_at = user.last_login_at
    await db.commit()

    await _log_auth_event(user.id, "auth.login_success", request, detail=f"username={username}")

    # Redirect to agreement page if user hasn't accepted current version
    target = "/dashboard/agreement" if await _needs_agreement(db, user) else "/dashboard"
    response = RedirectResponse(url=target, status_code=302)
    set_session_cookie(response, user.id)
    return response


@dashboard_router.get("/logout")
async def logout(request: Request):
    """Handle logout."""
    user_id = get_session_user_id(request)
    if user_id:
        await _log_auth_event(user_id, "auth.logout", request)
    response = RedirectResponse(url="/", status_code=302)
    clear_session_cookie(response)
    return response


# ---------------------------------------------------------------------------
# Use Agreement
# ---------------------------------------------------------------------------


async def _needs_agreement(db, user) -> bool:
    """Return True if the user needs to accept the current agreement."""
    agreement = await crud.get_agreement(db)
    if agreement["version"] is None:
        return False  # no agreement configured
    return user.agreement_version_accepted != agreement["version"]


@dashboard_router.get("/dashboard/agreement", response_class=HTMLResponse)
async def agreement_page(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Show the use agreement for acceptance."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    agreement = await crud.get_agreement(db)
    if agreement["version"] is None or user.agreement_version_accepted == agreement["version"]:
        return RedirectResponse(url="/dashboard", status_code=302)

    return templates.TemplateResponse(
        "user/agreement.html",
        {
            "request": request,
            "user": user,
            # Admin-authored HTML rendered with |safe: sanitize so a stored
            # <script>/on*/javascript: cannot execute in every viewer's session
            # (F-361b56cc2c).
            "agreement_text": sanitize_admin_html(agreement["text"]),
            "agreement_version": agreement["version"],
        },
    )


@dashboard_router.post("/dashboard/agreement")
async def accept_agreement(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle agreement acceptance."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    form = await request.form()
    submitted_version = int(form.get("version", 0))

    # Verify the submitted version matches the current version
    agreement = await crud.get_agreement(db)
    if agreement["version"] is None:
        return RedirectResponse(url="/dashboard", status_code=302)

    if submitted_version != agreement["version"]:
        # Agreement was updated while user was reading — show the new version
        return RedirectResponse(url="/dashboard/agreement", status_code=302)

    await crud.accept_agreement(db, user_id, submitted_version)
    await db.commit()
    return RedirectResponse(url="/dashboard", status_code=302)


@dashboard_router.get("/dashboard/use-agreement", response_class=HTMLResponse)
async def view_agreement(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Read-only view of the current use agreement."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    agreement = await crud.get_agreement(db)
    return templates.TemplateResponse(
        "user/use_agreement.html",
        {
            "request": request,
            "user": user,
            # Sanitized like the acceptance page (F-361b56cc2c).
            "agreement_text": sanitize_admin_html(agreement["text"]),
            "agreement_version": agreement["version"],
        },
    )


# User Dashboard
@dashboard_router.get("/dashboard", response_class=HTMLResponse)
async def user_dashboard(
    request: Request,
    pw_error: Optional[str] = None,
    pw_success: Optional[str] = None,
    key_error: Optional[str] = None,
    key_success: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """User dashboard."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return RedirectResponse(url="/login", status_code=302)

    # Support masquerade: admin sees target user's dashboard
    effective_id = await get_effective_user_id(request, db)
    user = await crud.get_user_by_id(db, effective_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    masquerade_user = None
    if effective_id != real_user_id:
        masquerade_user = user  # the target user we're viewing as

    # Check agreement (skip for admin masquerade)
    if not masquerade_user and await _needs_agreement(db, user):
        return RedirectResponse(url="/dashboard/agreement", status_code=302)

    resume = _resume_device_link(request)
    if resume:
        return resume

    # Get user's API keys
    api_keys = await crud.get_user_api_keys(db, effective_id, include_revoked=True)

    # Get quota — prefer Redis for tokens_used (consistent across workers)
    quota = await crud.get_user_quota(db, effective_id)
    from backend.app.core.redis_client import get_tokens as redis_get_tokens, is_available as redis_is_available
    tokens_used_display = 0
    if quota:
        if redis_is_available():
            redis_val = await redis_get_tokens(effective_id)
            tokens_used_display = redis_val if redis_val is not None else quota.tokens_used
        else:
            tokens_used_display = quota.tokens_used

    # Effective budget: a per-user override if one was granted, else the group's
    group_budget = effective_token_budget(user, quota)
    usage_percent = 0
    if quota and group_budget > 0:
        usage_percent = min(100, (tokens_used_display / group_budget) * 100)

    # Key limit info
    max_keys = user.group.max_api_keys if user.group else 16
    active_key_count = await crud.count_user_active_api_keys(db, effective_id)

    # Lifetime token usage: use the higher of the monotonic counter or SUM(requests)
    # (the counter may have been seeded low; SUM(requests) may shrink after retention)
    lifetime_map = await crud.get_user_token_totals(db, [effective_id])
    lifetime_data = lifetime_map.get(effective_id, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    lifetime_counter = quota.lifetime_tokens_used if quota else 0
    lifetime_tokens = max(lifetime_counter, lifetime_data["total_tokens"])

    # TTS preferences
    tts_enabled = await crud.get_config_json(db, "voice.tts_enabled", False)
    user_tts_voice = await crud.get_config_json(db, f"user.{effective_id}.tts_voice", "")
    user_tts_speed = await crud.get_config_json(db, f"user.{effective_id}.tts_speed", None)

    # Email opt-out preference
    email_optout = await crud.get_config_json(db, f"user.{effective_id}.email_optout", "")

    # Service key requests for this user (to show pending status)
    service_key_requests = await crud.get_user_service_key_requests(db, effective_id)
    # Paid key requests for this user (to show pending status)
    paid_key_requests = await crud.get_user_paid_key_requests(db, effective_id)

    return templates.TemplateResponse(
        "user/dashboard.html",
        {
            "request": request,
            "user": user,
            "api_keys": api_keys,
            "quota": quota,
            "tokens_used_display": tokens_used_display,
            "group_budget": group_budget,
            "usage_percent": usage_percent,
            "pw_error": pw_error,
            "pw_success": pw_success,
            "key_error": key_error,
            "key_success": key_success,
            "key_expiry_days": user.group.api_key_expiry_days if user.group else 45,
            "max_keys": max_keys,
            "active_key_count": active_key_count,
            "now_utc": datetime.now(timezone.utc),
            "masquerade_user": masquerade_user,
            "lifetime_tokens": lifetime_tokens,
            "lifetime_prompt_tokens": lifetime_data["prompt_tokens"],
            "lifetime_completion_tokens": lifetime_data["completion_tokens"],
            "tts_enabled": tts_enabled,
            "user_tts_voice": user_tts_voice or "",
            "user_tts_speed": user_tts_speed,
            "email_optout": email_optout,
            "service_key_requests": service_key_requests,
            "paid_key_requests": paid_key_requests,
        },
    )


@dashboard_router.get("/api/tts-voices")
async def api_tts_voices(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Return available TTS voices from upstream service or config fallback.

    Accepts session cookie auth (browser) or API key auth (programmatic).

    Query params:
        allowed_only=true  — filter to only voices in voice_api.tts_voices config
                             (used by user dashboard to restrict choices)
    """
    user_id = get_session_user_id(request)
    if not user_id:
        from backend.app.security.api_keys import api_key_rejection_reason, verify_api_key
        api_key_str = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        if not api_key_str:
            api_key_str = request.headers.get("X-API-Key", "").strip()
        if api_key_str:
            api_key = await verify_api_key(db, api_key_str)
            # Shared post-verify gate: rejects revoked, expired, and
            # inactive/deleted-user keys — same checks as authenticate_request
            if api_key and api_key_rejection_reason(api_key) is None:
                user_id = api_key.user.id
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    allowed_only = request.query_params.get("allowed_only", "").lower() == "true"

    # Load the admin-configured allowed voices list
    tts_voices_str = await crud.get_config_json(
        db, "voice_api.tts_voices", "af_heart\naf_bella\nam_adam\nam_michael"
    )
    allowed_voices = {v.strip() for v in tts_voices_str.split("\n") if v.strip()}

    voices = []
    source = "config"

    # Any TTS service can answer this — ask a registered backend if one is
    # available, otherwise the legacy config URL.
    from backend.app.services.voice_router import resolve_voice_backend

    tts_target = await resolve_voice_backend(db, "tts")
    if tts_target is not None:
        try:
            import httpx
            headers = {}
            if tts_target.api_key:
                headers["Authorization"] = f"Bearer {tts_target.api_key}"
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(
                    f"{tts_target.url}/v1/audio/voices", headers=headers
                )
                resp.raise_for_status()
                data = resp.json()
                # Kokoro returns {"voices": [{"id": "af_heart", ...}, ...]}
                voices_raw = data.get("voices", [])
                if voices_raw and isinstance(voices_raw[0], dict):
                    voices = [v.get("id") or v.get("name", "") for v in voices_raw]
                else:
                    voices = [str(v) for v in voices_raw]
                voices = [v for v in voices if v]
                if voices:
                    source = "upstream"
        except Exception:
            pass

    # Fallback to config list if upstream failed
    if not voices:
        voices = sorted(allowed_voices)

    # Filter to allowed voices when requested
    if allowed_only and allowed_voices:
        voices = [v for v in voices if v in allowed_voices]

    default_voice = await crud.get_config_json(db, "voice_api.default_voice", "af_heart")
    return JSONResponse({"voices": sorted(voices), "source": source, "default_voice": default_voice})


@dashboard_router.get("/dashboard/api/token-usage")
async def dashboard_token_usage(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Return current token usage for the logged-in user (live polling endpoint)."""
    real_user_id = get_session_user_id(request)
    if not real_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    effective_id = await get_effective_user_id(request, db)
    user = await crud.get_user_by_id(db, effective_id)
    if not user:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    quota = await crud.get_user_quota(db, effective_id)
    if not quota:
        return JSONResponse({"tokens_used": 0, "budget": 0, "lifetime_tokens": 0})

    from backend.app.core.redis_client import get_tokens as redis_get_tokens, is_available as redis_is_available
    if redis_is_available():
        redis_val = await redis_get_tokens(effective_id)
        tokens_used = redis_val if redis_val is not None else quota.tokens_used
    else:
        tokens_used = quota.tokens_used

    lifetime_map = await crud.get_user_token_totals(db, [effective_id])
    lifetime_data = lifetime_map.get(effective_id, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    lifetime_counter = quota.lifetime_tokens_used
    lifetime_tokens = max(lifetime_counter, lifetime_data["total_tokens"])

    group_budget = effective_token_budget(user, quota)
    return JSONResponse({
        "tokens_used": tokens_used,
        "budget": group_budget,
        "lifetime_tokens": lifetime_tokens,
        "lifetime_prompt_tokens": lifetime_data["prompt_tokens"],
        "lifetime_completion_tokens": lifetime_data["completion_tokens"],
    })


@dashboard_router.post("/dashboard/save-preference")
async def save_preference(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Save a user preference (e.g. tts_voice)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)
    effective_id = await get_effective_user_id(request, db)
    body = await request.json()
    key = body.get("key", "")
    value = body.get("value", "")
    allowed_keys = {"tts_voice", "tts_speed", "email_optout"}
    if key not in allowed_keys:
        return JSONResponse({"error": f"Invalid preference key: {key}"}, status_code=400)
    config_key = f"user.{effective_id}.{key}"
    if value:
        await crud.set_config(db, config_key, value)
    else:
        # Empty value = reset to default (delete the config)
        await crud.set_config(db, config_key, None)
    await db.commit()
    return JSONResponse({"ok": True})


@dashboard_router.post("/dashboard/change-password")
async def change_password(
    request: Request,
    current_password: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Change password for local (non-SSO) accounts."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or not user.password_hash:
        return RedirectResponse(url="/dashboard", status_code=302)

    # Validate current password (Argon2 verify offloaded off the event loop)
    if not await _verify_password_offloaded(current_password, user.password_hash):
        return RedirectResponse(url="/dashboard?pw_error=Current+password+is+incorrect", status_code=302)

    # Validate new password
    if len(new_password) < 8:
        return RedirectResponse(url="/dashboard?pw_error=New+password+must+be+at+least+8+characters", status_code=302)

    if new_password != confirm_password:
        return RedirectResponse(url="/dashboard?pw_error=Passwords+do+not+match", status_code=302)

    # Update password (Argon2 hashing offloaded off the event loop)
    user.password_hash = await asyncio.to_thread(hash_password, new_password)
    await db.commit()

    await _log_auth_event(user.id, "auth.password_change", request, detail=f"username={user.username}")

    return RedirectResponse(url="/dashboard?pw_success=Password+changed+successfully", status_code=302)


@dashboard_router.post("/dashboard/create-key")
async def create_api_key(
    request: Request,
    key_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new API key."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    # Check key limit
    max_keys = user.group.max_api_keys if user.group else 16
    active_count = await crud.count_user_active_api_keys(db, user_id)
    if active_count >= max_keys:
        return RedirectResponse(url="/dashboard?key_error=limit", status_code=302)

    # Calculate expiration from group settings
    expiry_days = user.group.api_key_expiry_days if user.group else 45
    expires_at = datetime.now(timezone.utc) + timedelta(days=expiry_days)

    # Generate new key
    full_key, key_hash, key_prefix, key_sha256 = generate_api_key()

    # Store in database
    new_key = await crud.create_api_key(
        db=db,
        user_id=user_id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        name=key_name,
        expires_at=expires_at,
        key_sha256=key_sha256,
    )
    # Audit the credential creation (prefix only — never the key material).
    await crud.log_admin_action(
        db, user_id=user_id, action="apikey.create",
        entity_type="api_key", entity_id=str(new_key.id),
        ip_address=get_client_ip(request),
        detail=f"name={key_name} prefix={key_prefix}",
    )
    await db.commit()

    # Show the key to user (only time they'll see it)
    return templates.TemplateResponse(
        "user/key_created.html",
        {
            "request": request,
            "api_key": full_key,
            "key_name": key_name,
            "expires_at": expires_at,
        },
    )


@dashboard_router.post("/dashboard/revoke-key/{key_id}")
async def revoke_key(
    request: Request,
    key_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Self-service revocation of the caller's own personal API key.

    Scoped to the session user and to non-service keys: service keys go
    through the request/approve flow, and nobody can revoke another
    user's key from here (admins use /admin/api-keys/{id}/revoke).
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    revoked = await crud.revoke_api_key(
        db, key_id, owner_user_id=user_id, allow_service=False
    )
    if not revoked:
        # key_error is the param the dashboard template actually renders
        return RedirectResponse(
            url="/dashboard?key_error=not_found", status_code=302
        )
    await crud.log_admin_action(
        db, user_id=user_id, action="apikey.revoke",
        entity_type="api_key", entity_id=str(key_id),
        ip_address=get_client_ip(request),
        detail=f"self-service prefix={revoked.key_prefix}",
    )
    await db.commit()

    return RedirectResponse(url="/dashboard", status_code=302)


@dashboard_router.post("/dashboard/renew-key/{key_id}")
async def renew_key(
    request: Request,
    key_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Self-service renewal of the caller's own personal API key.

    Same secret, new period: expires_at becomes now + the user's group key
    lifetime (api_key_expiry_days, 45 by default) and an expired key is
    reactivated.  Scoped to the session user and to non-service keys (service
    keys never expire); a revoked key cannot be renewed.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user:
        return RedirectResponse(url="/login", status_code=302)

    expiry_days = user.group.api_key_expiry_days if user.group else 45
    max_keys = user.group.max_api_keys if user.group else 16
    try:
        renewed = await crud.renew_api_key(
            db, key_id, owner_user_id=user_id, expiry_days=expiry_days,
            max_active=max_keys,
        )
    except ValueError:
        # Reactivating an expired key counts against the same cap as create.
        return RedirectResponse(url="/dashboard?key_error=limit", status_code=302)
    if not renewed:
        return RedirectResponse(
            url="/dashboard?key_error=not_renewable", status_code=302
        )
    await crud.log_admin_action(
        db, user_id=user_id, action="apikey.renew",
        entity_type="api_key", entity_id=str(key_id),
        ip_address=get_client_ip(request),
        detail=f"self-service prefix={renewed.key_prefix} days={expiry_days}",
    )
    await db.commit()
    return RedirectResponse(url="/dashboard?key_success=renewed", status_code=302)


def _admin_redirect_target(redirect_to: Optional[str]) -> str:
    """Allowlist the post-revoke redirect and rebuild it from the match.

    Only the user-detail page posts a redirect_to today; the returned value is
    reconstructed from the matched id, so no request-supplied bytes reach the
    Location header (open-redirect guard). A future template posting a new
    redirect_to value lands on /admin/api-keys until this allowlist is
    extended.
    """
    m = re.fullmatch(r"/admin/users/(\d+)", redirect_to or "")
    if m:
        return f"/admin/users/{int(m.group(1))}"
    return "/admin/api-keys"


@dashboard_router.post("/admin/api-keys/{key_id}/revoke")
async def admin_revoke_api_key(
    request: Request,
    key_id: int,
    redirect_to: str = Form("/admin/api-keys"),
    db: AsyncSession = Depends(get_async_db),
):
    """Admin revocation of any user's API key (personal or service)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Open-redirect guard: allowlist + reconstruct, never echo the raw value.
    redirect_to = _admin_redirect_target(redirect_to)

    revoked = await crud.revoke_api_key(db, key_id)
    if not revoked:
        return RedirectResponse(
            url=f"{redirect_to}?error=Key+not+found", status_code=302
        )

    await crud.log_admin_action(
        db, user_id=user_id, action="apikey.revoke",
        entity_type="api_key", entity_id=str(key_id),
        before_value={
            "key_prefix": revoked.key_prefix,
            "target_user_id": revoked.user_id,
            "is_service": revoked.is_service,
        },
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url=f"{redirect_to}?success=key_revoked", status_code=302
    )


@dashboard_router.get("/dashboard/request-quota", response_class=HTMLResponse)
async def request_quota_form(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Display quota request form."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)

    return templates.TemplateResponse(
        "user/request_quota.html",
        {"request": request, "user": user},
    )


@dashboard_router.post("/dashboard/request-quota")
async def submit_quota_request(
    request: Request,
    requested_tokens: int = Form(...),
    justification: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Submit quota increase request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    await crud.create_quota_request(
        db=db,
        user_id=user_id,
        request_type="quota_increase",
        justification=justification,
        requested_tokens=requested_tokens,
    )
    await db.commit()

    return RedirectResponse(url="/dashboard", status_code=302)


@dashboard_router.post("/dashboard/request-service-key")
async def submit_service_key_request(
    request: Request,
    api_key_id: int = Form(...),
    service_name: str = Form(...),
    reason: str = Form(...),
    alternative_contacts: str = Form(""),
    data_risk_level: str = Form("low"),
    compliance_other: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Submit a request to promote an API key to a service key."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    # Get form data for compliance_tags (multi-select)
    form = await request.form()
    tags = form.getlist("compliance_tags")
    compliance_tags_json = json.dumps(tags) if tags else None

    # Validate key belongs to user, is active, not already service
    key = await crud.get_api_key_by_id(db, api_key_id)
    if not key or key.user_id != user_id:
        return RedirectResponse(url="/dashboard", status_code=302)
    if key.status != ApiKeyStatus.ACTIVE or key.is_service:
        return RedirectResponse(url="/dashboard", status_code=302)

    # Check for existing pending request for this key
    user_requests = await crud.get_user_service_key_requests(db, user_id)
    for r in user_requests:
        if r.api_key_id == api_key_id and r.status == ServiceKeyRequestStatus.PENDING:
            return RedirectResponse(url="/dashboard", status_code=302)

    contacts_json = json.dumps([c.strip() for c in alternative_contacts.split(",") if c.strip()]) if alternative_contacts.strip() else None

    await crud.create_service_key_request(
        db=db,
        api_key_id=api_key_id,
        user_id=user_id,
        service_name=service_name,
        reason=reason,
        alternative_contacts=contacts_json,
        data_risk_level=data_risk_level,
        compliance_tags=compliance_tags_json,
        compliance_other=compliance_other.strip() or None,
    )
    await db.commit()

    return RedirectResponse(url="/dashboard", status_code=302)


@dashboard_router.post("/dashboard/request-service-key-revocation/{key_id}")
async def request_service_key_revocation(
    request: Request,
    key_id: int,
    reason: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """User requests revocation of their service key."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    # Validate key belongs to user and is a service key
    key = await crud.get_api_key_by_id(db, key_id)
    if not key or key.user_id != user_id or not key.is_service:
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.request_service_key_revocation(db, key_id, reason or "User requested revocation")
    await db.commit()

    return RedirectResponse(url="/dashboard", status_code=302)


@dashboard_router.post("/dashboard/request-paid-key")
async def submit_paid_key_request(
    request: Request,
    api_key_id: int = Form(...),
    billing_account_code: str = Form(...),
    notes: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Request that one of the user's keys become a paid key.

    The user designates an existing active key and supplies the institutional
    billing account code; an admin verifies the code and approves or denies.
    Mirrors the service-key request flow: no key is paid until approved.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    billing_account_code = (billing_account_code or "").strip()
    if not billing_account_code:
        return RedirectResponse(url="/dashboard?key_error=billing_code", status_code=302)

    # Validate the key belongs to the user and is active and not already paid
    key = await crud.get_api_key_by_id(db, api_key_id)
    if not key or key.user_id != user_id:
        return RedirectResponse(url="/dashboard", status_code=302)
    if key.status != ApiKeyStatus.ACTIVE or key.is_paid:
        return RedirectResponse(url="/dashboard", status_code=302)

    # Refuse a duplicate pending request for the same key
    user_requests = await crud.get_user_paid_key_requests(db, user_id)
    for r in user_requests:
        if r.api_key_id == api_key_id and r.status == PaidKeyRequestStatus.PENDING:
            return RedirectResponse(url="/dashboard", status_code=302)

    await crud.create_paid_key_request(
        db=db,
        api_key_id=api_key_id,
        user_id=user_id,
        billing_account_code=billing_account_code,
        notes=notes.strip() or None,
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="paid_key.request",
        entity_type="paid_key_request", entity_id=str(api_key_id),
        ip_address=get_client_ip(request),
        detail=f"billing_account_code={billing_account_code}",
    )
    await db.commit()

    return RedirectResponse(url="/dashboard", status_code=302)


# Admin Dashboard
@dashboard_router.get("/admin", response_class=HTMLResponse)
async def admin_dashboard(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin dashboard."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get backends
    registry = get_registry()
    backends = await registry.get_all_backends()

    # Get nodes
    nodes = await crud.get_all_nodes(db)

    # Get pending requests (quota + service key)
    pending_requests = await crud.get_pending_quota_requests(db)
    pending_service_key_requests = await crud.get_pending_service_key_requests(db)

    # Get scheduler stats
    scheduler = get_scheduler()
    scheduler_stats = await scheduler.get_stats()

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/dashboard.html",
        {
            "request": request,
            "user": user,
            **masq,
            "backends": backends,
            "nodes": nodes,
            "pending_requests": pending_requests,
            "pending_service_key_requests": pending_service_key_requests,
            "scheduler_stats": scheduler_stats,
            "is_force_offline": registry.is_force_offline,
        },
    )


@dashboard_router.post("/admin/system/toggle-online")
async def admin_toggle_system_online(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Toggle MindRouter system online/offline."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    was_offline = registry.is_force_offline
    if was_offline:
        await registry.force_online()
    else:
        await registry.force_offline()

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="system.toggle_online",
            entity_type="system", detail=f"{'online' if was_offline else 'offline'}",
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()

    return RedirectResponse(url="/admin", status_code=303)


@dashboard_router.get("/admin/users", response_class=HTMLResponse)
async def admin_users(
    request: Request,
    search: Optional[str] = None,
    group_id: Optional[str] = None,
    account_type: Optional[str] = None,
    sort: Optional[str] = None,
    dir: Optional[str] = None,
    page: int = 1,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin user management with search, sort, and pagination."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    parsed_group_id = int(group_id) if group_id and group_id.strip().isdigit() else None
    if account_type not in ("admin", "sso", "local"):
        account_type = None
    per_page = 25
    skip = (page - 1) * per_page
    sort_dir = dir if dir in ("asc", "desc") else "desc"
    users, total = await crud.get_users(
        db, skip=skip, limit=per_page, group_id=parsed_group_id, search=search,
        sort_by=sort, sort_dir=sort_dir, account_type=account_type,
    )
    groups = await crud.get_all_groups(db)
    total_pages = max(1, (total + per_page - 1) // per_page)

    # Fetch token totals for this page of users
    user_ids = [u.id for u in users]
    user_tokens = await crud.get_user_token_totals(db, user_ids)

    # Fetch quota tokens (current period) for each user from Redis, falling back to DB
    from backend.app.core.redis_client import get_tokens as redis_get_tokens, is_available as redis_is_available
    user_quota_tokens = {}
    for u in users:
        quota = await crud.get_user_quota(db, u.id)
        if quota:
            if redis_is_available():
                redis_val = await redis_get_tokens(u.id)
                user_quota_tokens[u.id] = redis_val if redis_val is not None else quota.tokens_used
            else:
                user_quota_tokens[u.id] = quota.tokens_used
        else:
            user_quota_tokens[u.id] = 0

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/users.html",
        {
            "request": request,
            "user": user,
            **masq,
            "users": users,
            "groups": groups,
            "total": total,
            "page": page,
            "total_pages": total_pages,
            "search": search or "",
            "group_id": group_id,
            "account_type": account_type,
            "sort": sort or "",
            "dir": sort_dir,
            "user_tokens": user_tokens,
            "user_quota_tokens": user_quota_tokens,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.get("/admin/requests", response_class=HTMLResponse)
async def admin_requests(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin request management."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    pending_requests = await crud.get_pending_quota_requests(db)
    pending_service_key_requests = await crud.get_pending_service_key_requests(db)
    pending_paid_key_requests = await crud.get_pending_paid_key_requests(db)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/requests.html",
        {
            "request": request,
            "user": user,
            **masq,
            "requests": pending_requests,
            "service_key_requests": pending_service_key_requests,
            "paid_key_requests": pending_paid_key_requests,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/requests/{request_id}/approve")
async def approve_request(
    request: Request,
    request_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Approve a quota/API key request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Optional granted amount from the form. Blank means "grant what was
    # asked for", which is what clicking Approve has always implied.
    form = await request.form()
    raw_granted = (form.get("granted_tokens") or "").strip()
    granted: Optional[int] = None
    if raw_granted:
        try:
            granted = int(raw_granted)
        except ValueError:
            return RedirectResponse(
                url="/admin/requests?error=Granted+tokens+must+be+a+number",
                status_code=302,
            )
        if granted < 0:
            return RedirectResponse(
                url="/admin/requests?error=Granted+tokens+cannot+be+negative",
                status_code=302,
            )

    try:
        quota_request = await crud.review_quota_request(
            db=db,
            request_id=request_id,
            reviewer_id=user_id,
            status=QuotaRequestStatus.APPROVED,
            granted_tokens=granted,
        )
    except ValueError as exc:
        return RedirectResponse(
            url=f"/admin/requests?error={quote_plus(str(exc))}", status_code=302,
        )
    if not quota_request:
        return RedirectResponse(
            url="/admin/requests?error=Request+not+found", status_code=302,
        )

    await crud.log_admin_action(
        db, user_id=user_id, action="quota.approve",
        entity_type="quota_request", entity_id=str(request_id),
        after_value={
            "granted_tokens": granted if granted is not None
            else quota_request.requested_tokens,
            "applied_to": "quotas.token_budget_override",
        },
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/requests?success=quota_granted", status_code=302)


@dashboard_router.post("/admin/requests/{request_id}/deny")
async def deny_request(
    request: Request,
    request_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Deny a quota/API key request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.review_quota_request(
        db=db,
        request_id=request_id,
        reviewer_id=user_id,
        status=QuotaRequestStatus.DENIED,
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="quota.deny",
        entity_type="quota_request", entity_id=str(request_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/requests", status_code=302)


@dashboard_router.post("/admin/service-key-requests/{request_id}/approve")
async def approve_service_key_request(
    request: Request,
    request_id: int,
    review_notes: str = Form(""),
    allow_ghost_creation: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Approve a service key request.

    Promotes the key and sets the ghost-creation toggle — the whole
    forwarded-user attribution switch for the key. With the toggle on, the
    X-OpenWebUI-User-Email header is read and the request attributed to that
    user (existing account, or a ghost minted for an unseen email); with it
    off, the header is ignored and the request lands on the key's owner.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.review_service_key_request(
        db=db,
        request_id=request_id,
        reviewer_id=user_id,
        approved=True,
        review_notes=review_notes.strip() or None,
        allow_ghost_creation=(allow_ghost_creation == "on"),
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="service_key.approve",
        entity_type="service_key_request", entity_id=str(request_id),
        detail=f"allow_ghost_creation={allow_ghost_creation == 'on'}",
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(url="/admin/requests", status_code=302)


@dashboard_router.post("/admin/service-key-requests/{request_id}/deny")
async def deny_service_key_request(
    request: Request,
    request_id: int,
    review_notes: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Deny a service key request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.review_service_key_request(
        db=db,
        request_id=request_id,
        reviewer_id=user_id,
        approved=False,
        review_notes=review_notes.strip() or None,
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="service_key.deny",
        entity_type="service_key_request", entity_id=str(request_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/requests", status_code=302)


@dashboard_router.post("/admin/paid-key-requests/{request_id}/approve")
async def approve_paid_key_request(
    request: Request,
    request_id: int,
    review_notes: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Approve a paid-key request: the designated key becomes paid."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.review_paid_key_request(
        db=db,
        request_id=request_id,
        reviewer_id=user_id,
        approved=True,
        review_notes=review_notes.strip() or None,
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="paid_key.approve",
        entity_type="paid_key_request", entity_id=str(request_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/requests", status_code=302)


@dashboard_router.post("/admin/paid-key-requests/{request_id}/deny")
async def deny_paid_key_request(
    request: Request,
    request_id: int,
    review_notes: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Deny a paid-key request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.review_paid_key_request(
        db=db,
        request_id=request_id,
        reviewer_id=user_id,
        approved=False,
        review_notes=review_notes.strip() or None,
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="paid_key.deny",
        entity_type="paid_key_request", entity_id=str(request_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/requests", status_code=302)


@dashboard_router.post("/admin/service-keys/{key_id}/revoke")
async def admin_revoke_service_key(
    request: Request,
    key_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin revokes a service key."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.revoke_service_key(db, key_id)
    await crud.log_admin_action(
        db, user_id=user_id, action="service_key.revoke",
        entity_type="api_key", entity_id=str(key_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/api-keys?type_filter=service", status_code=302)


@dashboard_router.get("/admin/billing", response_class=HTMLResponse)
async def admin_billing(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Billing admin: report config, last-sent status, manual send."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services import billing_report as br

    enabled = bool(await crud.get_config_json(db, br.KEY_ENABLED, False))
    recipient = str(await crud.get_config_json(db, br.KEY_RECIPIENT, "") or "")
    report_day = await crud.get_config_json(db, br.KEY_REPORT_DAY, 1)
    last_sent = await crud.get_config_json(db, br.KEY_LAST_SENT, None)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/billing.html",
        {
            "request": request,
            "user": user,
            **masq,
            "enabled": enabled,
            "recipient": recipient,
            "report_day": report_day,
            "last_sent": last_sent,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/billing/config")
async def update_billing_config(
    request: Request,
    enabled: str = Form(""),
    recipient: str = Form(""),
    report_day: str = Form("1"),
    db: AsyncSession = Depends(get_async_db),
):
    """Save the billing report configuration."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services import billing_report as br

    is_enabled = enabled.strip().lower() in ("1", "true", "on", "yes")
    recipient = (recipient or "").strip()
    try:
        day = int(report_day)
        if not (1 <= day <= 28):
            raise ValueError
    except (TypeError, ValueError):
        return RedirectResponse(
            url="/admin/billing?error=Report+day+must+be+1-28", status_code=302
        )

    await crud.set_config(db, br.KEY_ENABLED, is_enabled)
    await crud.set_config(db, br.KEY_RECIPIENT, recipient)
    await crud.set_config(db, br.KEY_REPORT_DAY, day)
    await crud.log_admin_action(
        db, user_id=user_id, action="billing.config",
        entity_type="app_config", entity_id="billing",
        after_value={"enabled": is_enabled, "recipient": recipient, "report_day": day},
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(url="/admin/billing?success=updated", status_code=302)


@dashboard_router.post("/admin/billing/send")
async def send_billing_report_now(
    request: Request,
    period: str = Form(""),
    dry_run: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Manually send (or preview) the billing report for a month."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services import billing_report as br

    period = (period or "").strip() or None
    is_dry = dry_run.strip().lower() in ("1", "true", "on", "yes")

    try:
        summary = await br.send_monthly_billing_report(
            db, force_period=period, dry_run=is_dry,
        )
    except Exception as e:
        logger.exception("billing_manual_send_failed")
        return RedirectResponse(
            url="/admin/billing?error=Send+failed", status_code=302
        )

    await crud.log_admin_action(
        db, user_id=user_id, action="billing.send",
        entity_type="app_config", entity_id="billing",
        after_value={
            "period": summary.get("period"),
            "dry_run": is_dry,
            "sent": summary.get("sent"),
            "reason": summary.get("reason"),
        },
        ip_address=get_client_ip(request),
    )
    await db.commit()

    if summary.get("sent"):
        return RedirectResponse(
            url=f"/admin/billing?success=Sent+report+for+{summary.get('period')}",
            status_code=302,
        )
    reason = summary.get("reason") or ("preview" if is_dry else "not sent")
    return RedirectResponse(
        url=f"/admin/billing?error=Report+not+sent:+{reason}", status_code=302
    )


@dashboard_router.get("/admin/models", response_class=HTMLResponse)
async def admin_models(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin model management."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    grouped_models = await crud.get_models_grouped_by_name(db)

    # Get Ollama backends for pull/delete UI
    all_backends = await crud.get_all_backends(db)
    ollama_backends = [
        {
            "id": b.id,
            "name": b.name,
            "url": b.url,
            "node_id": b.node_id,
            "node_name": b.node.name if b.node else None,
            "has_sidecar": bool(b.node and b.node.sidecar_url),
            "status": b.status.value,
        }
        for b in all_backends
        if b.engine == BackendEngine.OLLAMA
    ]

    # Model aliases
    aliases = await crud.get_all_model_aliases(db)
    model_names = sorted(grouped_models.keys())

    from backend.app.core.reasoning import FORWARD_HISTORY_DEFAULT, FORWARD_HISTORY_KEY
    forward_history = bool(await crud.get_config_json(db, FORWARD_HISTORY_KEY, FORWARD_HISTORY_DEFAULT))

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/models.html",
        {
            "request": request,
            "user": user,
            **masq,
            "forward_history": forward_history,
            "grouped_models": grouped_models,
            "ollama_backends": ollama_backends,
            "aliases": aliases,
            "model_names": model_names,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/models/create-alias")
async def create_model_alias(
    request: Request,
    alias_name: str = Form(...),
    target_model: str = Form(...),
    description: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new model alias."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or not user.group or not user.group.is_admin:
        return RedirectResponse(url="/admin/models?error=Permission+denied", status_code=302)

    alias_name = alias_name.strip()
    target_model = target_model.strip()
    desc = description.strip() or None

    if not alias_name or not target_model:
        return RedirectResponse(url="/admin/models?error=Alias+name+and+target+model+are+required", status_code=302)

    try:
        await crud.create_model_alias(db, alias_name, target_model, desc)
        registry = get_registry()
        await registry.invalidate_alias_cache()
        await crud.log_admin_action(db, user.id, "create_model_alias", entity_type="model_alias", detail=f"{alias_name} -> {target_model}")
        return RedirectResponse(url="/admin/models?success=alias_created", status_code=302)
    except Exception as e:
        return RedirectResponse(url=f"/admin/models?error=Failed+to+create+alias:+{str(e)[:80]}", status_code=302)


@dashboard_router.post("/admin/models/update-alias")
async def update_model_alias(
    request: Request,
    alias_id: int = Form(...),
    target_model: str = Form(...),
    description: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Update an existing model alias."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or not user.group or not user.group.is_admin:
        return RedirectResponse(url="/admin/models?error=Permission+denied", status_code=302)

    target_model = target_model.strip()
    desc = description.strip() or None

    alias = await crud.update_model_alias(db, alias_id, target_model, desc)
    if not alias:
        return RedirectResponse(url="/admin/models?error=Alias+not+found", status_code=302)

    registry = get_registry()
    await registry.invalidate_alias_cache()
    await crud.log_admin_action(db, user.id, "update_model_alias", entity_type="model_alias", detail=f"{alias.alias_name} -> {target_model}")
    return RedirectResponse(url="/admin/models?success=alias_updated", status_code=302)


@dashboard_router.post("/admin/models/delete-alias")
async def delete_model_alias(
    request: Request,
    alias_id: int = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a model alias."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or not user.group or not user.group.is_admin:
        return RedirectResponse(url="/admin/models?error=Permission+denied", status_code=302)

    deleted = await crud.delete_model_alias(db, alias_id)
    if not deleted:
        return RedirectResponse(url="/admin/models?error=Alias+not+found", status_code=302)

    registry = get_registry()
    await registry.invalidate_alias_cache()
    await crud.log_admin_action(db, user.id, "delete_model_alias", entity_type="model_alias", detail=f"alias_id={alias_id}")
    return RedirectResponse(url="/admin/models?success=alias_deleted", status_code=302)


@dashboard_router.post("/admin/models/toggle-multimodal")
async def toggle_model_multimodal(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Toggle the multimodal override for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get current state from first model with this name
    from backend.app.db.models import Model
    from sqlalchemy import select
    result = await db.execute(select(Model).where(Model.name == model_name).limit(1))
    model = result.scalar_one_or_none()
    if not model:
        return RedirectResponse(
            url="/admin/models?error=Model+not+found", status_code=302
        )

    # Toggle: flip the current supports_multimodal value and set as override for all
    new_value = not model.supports_multimodal
    await crud.set_multimodal_override_by_name(db, model_name, new_value)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.toggle_multimodal",
        entity_type="model", entity_id=model_name,
        after_value={"supports_multimodal": new_value},
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=updated", status_code=302
    )


@dashboard_router.post("/admin/models/reset-multimodal")
async def reset_model_multimodal(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Reset multimodal override to auto-detect for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.set_multimodal_override_by_name(db, model_name, None)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.reset_multimodal",
        entity_type="model", entity_id=model_name,
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=reset", status_code=302
    )


@dashboard_router.post("/admin/models/set-pricing")
async def set_model_pricing(
    request: Request,
    model_name: str = Form(...),
    is_paid: str = Form(""),
    price_per_million_prompt: str = Form(""),
    price_per_million_completion: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Set pricing for all instances of a model (migration 095).

    Prices are USD per 1,000,000 tokens. A model is billable only when is_paid
    AND both prices are set; otherwise it behaves as free. Blank prices clear
    them. Validated here so a bad value never reaches the ledger.
    """
    import decimal as _decimal

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    paid = is_paid.strip().lower() in ("1", "true", "on", "yes")

    def _parse_price(raw: str) -> Optional[_decimal.Decimal]:
        raw = (raw or "").strip()
        if not raw:
            return None
        try:
            value = _decimal.Decimal(raw)
        except _decimal.InvalidOperation:
            return None
        if value < 0:
            return None
        return value

    p_prompt = _parse_price(price_per_million_prompt)
    p_completion = _parse_price(price_per_million_completion)
    if (price_per_million_prompt or "").strip() and p_prompt is None:
        return RedirectResponse(
            url="/admin/models?error=Invalid+prompt+price", status_code=302
        )
    if (price_per_million_completion or "").strip() and p_completion is None:
        return RedirectResponse(
            url="/admin/models?error=Invalid+completion+price", status_code=302
        )

    from backend.app.db.models import Model
    from sqlalchemy import select
    result = await db.execute(select(Model).where(Model.name == model_name).limit(1))
    model = result.scalar_one_or_none()
    if not model:
        return RedirectResponse(
            url="/admin/models?error=Model+not+found", status_code=302
        )

    await crud.set_pricing_by_name(db, model_name, paid, p_prompt, p_completion)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.set_pricing",
        entity_type="model", entity_id=model_name,
        after_value={
            "is_paid": paid,
            "price_per_million_prompt": str(p_prompt) if p_prompt is not None else None,
            "price_per_million_completion": str(p_completion) if p_completion is not None else None,
        },
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=updated", status_code=302
    )


@dashboard_router.post("/admin/models/toggle-thinking")
async def toggle_model_thinking(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Toggle the thinking override for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.db.models import Model
    from sqlalchemy import select
    result = await db.execute(select(Model).where(Model.name == model_name).limit(1))
    model = result.scalar_one_or_none()
    if not model:
        return RedirectResponse(
            url="/admin/models?error=Model+not+found", status_code=302
        )

    new_value = not model.supports_thinking
    await crud.set_thinking_override_by_name(db, model_name, new_value)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.toggle_thinking",
        entity_type="model", entity_id=model_name,
        after_value={"supports_thinking": new_value},
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=updated", status_code=302
    )


@dashboard_router.post("/admin/models/reset-thinking")
async def reset_model_thinking(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Reset thinking override to auto-detect for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.set_thinking_override_by_name(db, model_name, None)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.reset_thinking",
        entity_type="model", entity_id=model_name,
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=reset", status_code=302
    )


def _reset_reasoning_history_caches() -> None:
    """Apply a reasoning-history change at once in this worker (others pick
    it up within the 30 s cache TTL)."""
    try:
        from backend.app.services import inference as _inf
        _inf.reset_reasoning_history_caches()
    except Exception:
        logger.warning("reasoning_history_cache_reset_failed")


@dashboard_router.post("/admin/models/toggle-reasoning-history")
async def toggle_model_reasoning_history(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Flip whether earlier reasoning is forwarded to all instances of a model.

    The new value is the opposite of what the model gets now (its override,
    else the fleet setting) and is stored as an override.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.db.models import Model
    from sqlalchemy import select
    from backend.app.core.reasoning import FORWARD_HISTORY_DEFAULT, FORWARD_HISTORY_KEY, forward_history_for
    result = await db.execute(select(Model.reasoning_history_override).where(Model.name == model_name))
    overrides = [row[0] for row in result.all()]
    if not overrides:
        return RedirectResponse(
            url="/admin/models?error=Model+not+found", status_code=302
        )

    # Every row of the name carries the same override (set together, inherited
    # by new replicas); read any set one, else the fleet setting applies.
    current = next((o for o in overrides if o is not None), None)
    fleet = bool(await crud.get_config_json(db, FORWARD_HISTORY_KEY, FORWARD_HISTORY_DEFAULT))
    new_value = not forward_history_for(current, fleet)
    await crud.set_reasoning_history_override_by_name(db, model_name, new_value)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.toggle_reasoning_history",
        entity_type="model", entity_id=model_name,
        after_value={"reasoning_history_override": new_value},
        ip_address=get_client_ip(request),
    )
    await db.commit()
    _reset_reasoning_history_caches()

    return RedirectResponse(
        url="/admin/models?success=updated", status_code=302
    )


@dashboard_router.post("/admin/models/reset-reasoning-history")
async def reset_model_reasoning_history(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Return all instances of a model to the fleet reasoning-history setting."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.set_reasoning_history_override_by_name(db, model_name, None)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.reset_reasoning_history",
        entity_type="model", entity_id=model_name,
        ip_address=get_client_ip(request),
    )
    await db.commit()
    _reset_reasoning_history_caches()

    return RedirectResponse(
        url="/admin/models?success=reset", status_code=302
    )


@dashboard_router.post("/admin/models/toggle-tools")
async def toggle_model_tools(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Toggle the tools override for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from sqlalchemy import select
    from backend.app.db.models import Model

    result = await db.execute(select(Model).where(Model.name == model_name).limit(1))
    model = result.scalar_one_or_none()
    if not model:
        return RedirectResponse(
            url="/admin/models?error=Model+not+found", status_code=302
        )

    new_value = not model.supports_tools
    await crud.set_tools_override_by_name(db, model_name, new_value)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.toggle_tools",
        entity_type="model", entity_id=model_name,
        after_value={"supports_tools": new_value},
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=updated", status_code=302
    )


@dashboard_router.post("/admin/models/reset-tools")
async def reset_model_tools(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Reset tools override to auto-detect for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    await crud.set_tools_override_by_name(db, model_name, None)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.reset_tools",
        entity_type="model", entity_id=model_name,
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=reset", status_code=302
    )


@dashboard_router.post("/admin/models/update-metadata")
async def update_model_metadata(
    request: Request,
    model_name: str = Form(...),
    family: Optional[str] = Form(None),
    parameter_count: Optional[str] = Form(None),
    quantization: Optional[str] = Form(None),
    context_length: Optional[str] = Form(None),
    embedding_length: Optional[str] = Form(None),
    head_count: Optional[str] = Form(None),
    layer_count: Optional[str] = Form(None),
    feed_forward_length: Optional[str] = Form(None),
    model_format: Optional[str] = Form(None),
    parent_model: Optional[str] = Form(None),
    capabilities: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    model_url: Optional[str] = Form(None),
    huggingface_url: Optional[str] = Form(None),
    modality: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Update metadata overrides for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    def _str_or_none(val: Optional[str]) -> Optional[str]:
        return val.strip() if val and val.strip() else None

    def _int_or_none(val: Optional[str]) -> Optional[int]:
        if val and val.strip():
            try:
                return int(val.strip())
            except ValueError:
                return None
        return None

    # Build overrides dict — empty string means clear the override (None)
    overrides = {
        "family_override": _str_or_none(family),
        "parameter_count_override": _str_or_none(parameter_count),
        "quantization_override": _str_or_none(quantization),
        "context_length_override": _int_or_none(context_length),
        "embedding_length_override": _int_or_none(embedding_length),
        "head_count_override": _int_or_none(head_count),
        "layer_count_override": _int_or_none(layer_count),
        "feed_forward_length_override": _int_or_none(feed_forward_length),
        "model_format_override": _str_or_none(model_format),
        "parent_model_override": _str_or_none(parent_model),
        # Direct fields (admin-only)
        "description": _str_or_none(description),
        "model_url": _str_or_none(model_url),
        "huggingface_url": _str_or_none(huggingface_url),
    }

    # Capabilities: comma-separated -> JSON array, or None to clear
    cap_str = _str_or_none(capabilities)
    if cap_str:
        cap_list = [c.strip() for c in cap_str.split(",") if c.strip()]
        overrides["capabilities_override"] = json.dumps(cap_list)
    else:
        overrides["capabilities_override"] = None

    # Modality override (migration 100): an explicit value wins over the
    # discovery heuristic in routing; empty/None clears back to auto-detect.
    mod_str = _str_or_none(modality)
    if mod_str:
        try:
            overrides["modality_override"] = Modality(mod_str)
        except ValueError:
            return RedirectResponse(
                url=f"/admin/models?error=Unknown+modality+{mod_str}", status_code=302
            )
    else:
        overrides["modality_override"] = None

    await crud.update_model_overrides_by_name(db, model_name, overrides)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.update_metadata",
        entity_type="model", entity_id=model_name,
        after_value=overrides,
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=metadata_updated", status_code=302
    )


@dashboard_router.post("/admin/models/reset-overrides")
async def reset_model_overrides(
    request: Request,
    model_name: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Reset all metadata overrides for all instances of a model."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    overrides = {
        "family_override": None,
        "parameter_count_override": None,
        "quantization_override": None,
        "context_length_override": None,
        "embedding_length_override": None,
        "head_count_override": None,
        "layer_count_override": None,
        "feed_forward_length_override": None,
        "model_format_override": None,
        "parent_model_override": None,
        "capabilities_override": None,
        "description": None,
        "model_url": None,
    }
    await crud.update_model_overrides_by_name(db, model_name, overrides)
    await crud.log_admin_action(
        db, user_id=user_id, action="model.reset_overrides",
        entity_type="model", entity_id=model_name,
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return RedirectResponse(
        url="/admin/models?success=overrides_reset", status_code=302
    )


@dashboard_router.get("/admin/nodes", response_class=HTMLResponse)
async def admin_nodes(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin node management."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    nodes = await crud.get_all_nodes(db)

    # Build node data with backends and GPU devices
    node_data = []
    for node in nodes:
        # Get backends on this node
        all_backends = await crud.get_all_backends(db)
        node_backends = [b for b in all_backends if b.node_id == node.id]
        gpu_devices = await crud.get_gpu_devices_for_node(db, node.id)

        node_data.append({
            "node": node,
            "backends": node_backends,
            "gpu_devices": gpu_devices,
        })

    settings = get_settings()
    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/nodes.html",
        {
            "request": request,
            "user": user,
            **masq,
            "nodes": node_data,
            "app_version": settings.app_version,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/nodes/register")
async def register_node(
    request: Request,
    name: str = Form(...),
    hostname: Optional[str] = Form(None),
    sidecar_url: Optional[str] = Form(None),
    sidecar_key: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Register a new node."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        existing = await crud.get_node_by_name(db, name)
        if existing:
            return RedirectResponse(
                url="/admin/nodes?error=Node+name+already+exists", status_code=302
            )

        hostname_val = hostname if hostname else None
        sidecar_url_val = sidecar_url if sidecar_url else None
        sidecar_key_val = sidecar_key if sidecar_key else None

        registry = get_registry()
        await registry.register_node(
            name=name,
            hostname=hostname_val,
            sidecar_url=sidecar_url_val,
            sidecar_key=sidecar_key_val,
        )
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="node.register",
                entity_type="node", entity_id=name,
                after_value={"hostname": hostname_val, "sidecar_url": sidecar_url_val},
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/nodes?success=registered", status_code=302)
    except Exception:
        return RedirectResponse(url="/admin/nodes?error=Registration+failed", status_code=302)


@dashboard_router.post("/admin/nodes/{node_id}/edit")
async def edit_node(
    request: Request,
    node_id: int,
    name: str = Form(...),
    hostname: Optional[str] = Form(None),
    sidecar_url: Optional[str] = Form(None),
    sidecar_key: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Edit an existing node."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        kwargs = {"name": name}
        clear_fields = []

        hostname_val = hostname if hostname else None
        if hostname_val is not None:
            kwargs["hostname"] = hostname_val
        else:
            clear_fields.append("hostname")

        sidecar_url_val = sidecar_url if sidecar_url else None
        if sidecar_url_val is not None:
            kwargs["sidecar_url"] = sidecar_url_val
        else:
            clear_fields.append("sidecar_url")

        # Empty sidecar_key means "keep current" — only update if provided
        if sidecar_key and sidecar_key.strip():
            kwargs["sidecar_key"] = sidecar_key.strip()

        if clear_fields:
            kwargs["_clear_fields"] = clear_fields

        registry = get_registry()
        await registry.update_node(node_id, **kwargs)
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="node.edit",
                entity_type="node", entity_id=str(node_id),
                after_value={"name": name, "hostname": hostname_val, "sidecar_url": sidecar_url_val},
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/nodes?success=updated", status_code=302)
    except Exception as e:
        error_msg = str(e).replace(" ", "+")
        return RedirectResponse(url=f"/admin/nodes?error={error_msg}", status_code=302)


@dashboard_router.post("/admin/nodes/{node_id}/remove")
async def remove_node(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Remove a node."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    removed = await registry.remove_node(node_id)
    if removed:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="node.remove",
                entity_type="node", entity_id=str(node_id),
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/nodes?success=removed", status_code=302)
    else:
        return RedirectResponse(
            url="/admin/nodes?error=Cannot+remove+node+with+active+backends", status_code=302
        )


@dashboard_router.post("/admin/nodes/{node_id}/refresh")
async def refresh_node(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Refresh node sidecar data."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    await registry.refresh_node(node_id)
    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="node.refresh",
            entity_type="node", entity_id=str(node_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()
    return RedirectResponse(url="/admin/nodes?success=refreshed", status_code=302)


@dashboard_router.post("/admin/nodes/{node_id}/take-offline")
async def take_node_offline(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Take a node offline: disable all its backends and mark node offline."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"ok": False, "error": "Not authenticated"}, status_code=401)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return JSONResponse({"ok": False, "error": "Forbidden"}, status_code=403)

    from backend.app.db.models import NodeStatus

    all_backends = await crud.get_all_backends(db)
    node_backends = [b for b in all_backends if b.node_id == node_id]

    registry = get_registry()
    for b in node_backends:
        await registry.disable_backend(b.id)

    await crud.update_node_status(db, node_id, NodeStatus.OFFLINE)
    await crud.log_admin_action(
        db, user_id=user_id, action="node.take_offline",
        entity_type="node", entity_id=str(node_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return JSONResponse({"ok": True})


@dashboard_router.post("/admin/nodes/{node_id}/bring-online")
async def bring_node_online(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Bring a node back online: re-enable all its backends."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.db.models import NodeStatus

    all_backends = await crud.get_all_backends(db)
    node_backends = [b for b in all_backends if b.node_id == node_id]

    registry = get_registry()
    for b in node_backends:
        await registry.enable_backend(b.id)

    await crud.update_node_status(db, node_id, NodeStatus.ONLINE)
    await crud.log_admin_action(
        db, user_id=user_id, action="node.bring_online",
        entity_type="node", entity_id=str(node_id),
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(url="/admin/nodes?success=brought_online", status_code=302)


@dashboard_router.get("/admin/nodes/{node_id}/active-requests")
async def node_active_requests(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Return the count of active (in-flight) requests on this node's backends."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    all_backends = await crud.get_all_backends(db)
    backend_ids = [b.id for b in all_backends if b.node_id == node_id]

    count = await crud.get_active_request_count_for_node_backends(db, backend_ids)
    return JSONResponse({"count": count})


@dashboard_router.post("/admin/nodes/{node_id}/force-drain")
async def force_drain_node(
    request: Request,
    node_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Force-cancel all active requests on this node's backends."""
    user_id = get_session_user_id(request)
    if not user_id:
        return JSONResponse({"ok": False, "error": "Not authenticated"}, status_code=401)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return JSONResponse({"ok": False, "error": "Forbidden"}, status_code=403)

    all_backends = await crud.get_all_backends(db)
    backend_ids = [b.id for b in all_backends if b.node_id == node_id]

    cancelled = await crud.cancel_active_requests_for_backends(db, backend_ids)
    await crud.log_admin_action(
        db, user_id=user_id, action="node.force_drain",
        entity_type="node", entity_id=str(node_id),
        detail=f"cancelled {cancelled} requests",
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return JSONResponse({"ok": True, "cancelled": cancelled})


@dashboard_router.get("/admin/backends", response_class=HTMLResponse)
async def admin_backends(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin backend management."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    backends = await registry.get_all_backends()
    nodes = await crud.get_all_nodes(db)

    # Get telemetry for each backend
    backend_data = []
    for backend in backends:
        telemetry = await registry.get_telemetry(backend.id)
        models = await registry.get_backend_models(backend.id)
        backend_data.append({
            "backend": backend,
            "telemetry": telemetry,
            "models": models,
        })

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/backends.html",
        {
            "request": request,
            "user": user,
            **masq,
            "backends": backend_data,
            "nodes": nodes,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/backends/register")
async def register_backend(
    request: Request,
    name: str = Form(...),
    url: str = Form(...),
    engine: str = Form(...),
    max_concurrent: int = Form(4),
    gpu_memory_gb: Optional[str] = Form(None),
    gpu_type: Optional[str] = Form(None),
    node_id: Optional[str] = Form(None),
    gpu_indices: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Register a new backend."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        engine_enum = BackendEngine(engine)
        gpu_mem = float(gpu_memory_gb) if gpu_memory_gb else None
        gpu_type_val = gpu_type if gpu_type else None

        # Parse node_id
        node_id_val = int(node_id) if node_id else None

        # Parse gpu_indices (e.g., "0,1,2" -> [0, 1, 2])
        gpu_indices_val = None
        if gpu_indices and gpu_indices.strip():
            gpu_indices_val = [int(x.strip()) for x in gpu_indices.split(",") if x.strip()]

        # Check for duplicate name
        existing = await crud.get_backend_by_name(db, name)
        if existing:
            return RedirectResponse(
                url="/admin/backends?error=Backend+name+already+exists", status_code=302
            )

        registry = get_registry()
        await registry.register_backend(
            name=name,
            url=url,
            engine=engine_enum,
            max_concurrent=max_concurrent,
            gpu_memory_gb=gpu_mem,
            gpu_type=gpu_type_val,
            node_id=node_id_val,
            gpu_indices=gpu_indices_val,
            api_key=api_key.strip() if api_key else None,
        )
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="backend.register",
                entity_type="backend", entity_id=name,
                after_value={"url": url, "engine": engine, "max_concurrent": max_concurrent, "api_key_set": bool(api_key)},
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/backends?success=registered", status_code=302)
    except Exception:
        return RedirectResponse(url="/admin/backends?error=Registration+failed", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/edit")
async def edit_backend(
    request: Request,
    backend_id: int,
    name: str = Form(...),
    url: str = Form(...),
    engine: str = Form(...),
    max_concurrent: int = Form(4),
    gpu_memory_gb: Optional[str] = Form(None),
    gpu_type: Optional[str] = Form(None),
    node_id: Optional[str] = Form(None),
    gpu_indices: Optional[str] = Form(None),
    api_key: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Edit an existing backend."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        engine_enum = BackendEngine(engine)
        gpu_mem = float(gpu_memory_gb) if gpu_memory_gb else None
        gpu_type_val = gpu_type if gpu_type else None
        node_id_val = int(node_id) if node_id else None

        gpu_indices_val = None
        if gpu_indices and gpu_indices.strip():
            gpu_indices_val = [int(x.strip()) for x in gpu_indices.split(",") if x.strip()]

        kwargs = {
            "name": name,
            "url": url,
            "engine": engine_enum,
            "max_concurrent": max_concurrent,
        }
        clear_fields = []
        if gpu_mem is not None:
            kwargs["gpu_memory_gb"] = gpu_mem
        else:
            clear_fields.append("gpu_memory_gb")
        if gpu_type_val is not None:
            kwargs["gpu_type"] = gpu_type_val
        else:
            clear_fields.append("gpu_type")
        if node_id_val is not None:
            kwargs["node_id"] = node_id_val
        else:
            clear_fields.append("node_id")
        if gpu_indices_val is not None:
            kwargs["gpu_indices"] = gpu_indices_val
        else:
            clear_fields.append("gpu_indices")
        # An empty/blank api_key field means "keep the stored key" — the form
        # never renders the value back, so a blank submit must not erase it.
        if api_key and api_key.strip():
            kwargs["api_key"] = api_key.strip()
        if clear_fields:
            kwargs["_clear_fields"] = clear_fields

        registry = get_registry()
        await registry.update_backend(backend_id, **kwargs)
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="backend.edit",
                entity_type="backend", entity_id=str(backend_id),
                after_value={"name": name, "url": url, "engine": engine, "max_concurrent": max_concurrent, "api_key_set": bool(api_key and api_key.strip())},
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/backends?success=updated", status_code=302)
    except Exception as e:
        error_msg = str(e).replace(" ", "+")
        return RedirectResponse(url=f"/admin/backends?error={error_msg}", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/disable")
async def disable_backend(
    request: Request,
    backend_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Disable a backend."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    await registry.disable_backend(backend_id)
    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="backend.disable",
            entity_type="backend", entity_id=str(backend_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()
    return RedirectResponse(url="/admin/backends?success=disabled", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/drain")
async def drain_backend(
    request: Request,
    backend_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Start draining a backend (stop new requests, let in-flight finish)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    await registry.drain_backend(backend_id)
    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="backend.drain",
            entity_type="backend", entity_id=str(backend_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()
    return RedirectResponse(url="/admin/backends?success=draining", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/enable")
async def enable_backend(
    request: Request,
    backend_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Enable a backend."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    await registry.enable_backend(backend_id)
    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="backend.enable",
            entity_type="backend", entity_id=str(backend_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()
    return RedirectResponse(url="/admin/backends?success=enabled", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/remove")
async def remove_backend(
    request: Request,
    backend_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Remove/unregister a backend."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    removed = await registry.remove_backend(backend_id)
    if removed:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="backend.remove",
                entity_type="backend", entity_id=str(backend_id),
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(url="/admin/backends?success=removed", status_code=302)
    else:
        return RedirectResponse(url="/admin/backends?error=Backend+not+found", status_code=302)


@dashboard_router.post("/admin/backends/{backend_id}/refresh")
async def refresh_backend(
    request: Request,
    backend_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Refresh backend capabilities."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    registry = get_registry()
    await registry.refresh_backend(backend_id)
    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="backend.refresh",
            entity_type="backend", entity_id=str(backend_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()
    return RedirectResponse(url="/admin/backends?success=refreshed", status_code=302)


@dashboard_router.get("/admin/metrics", response_class=HTMLResponse)
async def admin_metrics(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin GPU metrics dashboard."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    masq = await _admin_masquerade_context(request, user, db)
    current_tz = await crud.get_config_json(db, "display.timezone", _tz_cache["name"])
    return templates.TemplateResponse(
        "admin/metrics.html",
        {"request": request, "user": user, "current_timezone": current_tz, **masq},
    )


@dashboard_router.get("/admin/energy", response_class=HTMLResponse)
async def admin_energy(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin energy & power monitoring dashboard."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    current_tz = await crud.get_config_json(db, "display.timezone", _tz_cache["name"])
    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/energy.html",
        {"request": request, "user": user, **masq, "current_timezone": current_tz},
    )


@dashboard_router.get("/admin/audit", response_class=HTMLResponse)
async def admin_audit(
    request: Request,
    # Which log this page is showing. "requests" (inference) is the default and
    # the historical behaviour; "web_search" switches to the first-class
    # outbound-search audit entity, which has its own columns and filters.
    kind: Optional[str] = None,
    provider_filter: Optional[str] = None,
    source_filter: Optional[str] = None,
    http_status_filter: Optional[str] = None,
    dlp_action_filter: Optional[str] = None,
    search: Optional[str] = None,
    request_uuid: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: Optional[str] = None,
    cursor: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin audit log viewer with hybrid pagination.

    Pages 1-20: OFFSET-based (fast, gives page numbers).
    Beyond page 20 or cursor param: keyset-based (constant time).
    page=last: jump to the final page.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.db.models import RequestStatus

    kind = (kind or "requests").strip().lower()
    if kind not in AUDIT_KINDS:
        kind = "requests"
    if kind == "web_search":
        return await _render_web_search_audit(
            request, user, db,
            provider_filter=provider_filter,
            source_filter=source_filter,
            http_status_filter=http_status_filter,
            dlp_action_filter=dlp_action_filter,
            status_filter=status_filter,
            user_id_filter=user_id_filter,
            search=search,
            start_date=start_date,
            end_date=end_date,
            page=page,
        )

    per_page = 50
    max_numbered_pages = 20

    # Parse filters
    parsed_user_id: Optional[int] = None
    if user_id_filter and user_id_filter.strip().isdigit():
        parsed_user_id = int(user_id_filter.strip())
    parsed_status = None
    if status_filter:
        try:
            parsed_status = RequestStatus(status_filter)
        except ValueError:
            pass
    parsed_start = None
    parsed_end = None
    if start_date:
        try:
            parsed_start = datetime.fromisoformat(start_date)
        except ValueError:
            pass
    if end_date:
        try:
            parsed_end = datetime.fromisoformat(end_date)
        except ValueError:
            pass

    # Determine pagination mode
    cursor_before = None
    current_page = None
    is_last_page = False
    using_cursor = False

    if page == "last":
        is_last_page = True
    elif cursor and cursor.isdigit():
        cursor_before = int(cursor)
        using_cursor = True
    elif page and page.isdigit():
        current_page = max(1, int(page))
    else:
        current_page = 1

    filter_kwargs = dict(
        user_id=parsed_user_id, model=model_filter, status=parsed_status,
        start_date=parsed_start, end_date=parsed_end, search_text=search,
        request_uuid=request_uuid,
    )

    audit_requests, total = await crud.search_requests(
        db,
        **filter_kwargs,
        cursor_before=cursor_before,
        page=current_page,
        last_page=is_last_page,
        limit=per_page,
    )

    total_pages = max(1, (total + per_page - 1) // per_page)

    # Build next-page cursor from the last row's ID
    next_cursor = None
    if len(audit_requests) == per_page:
        next_cursor = audit_requests[-1].id

    # Determine which page numbers to show (up to max_numbered_pages)
    show_numbered = min(total_pages, max_numbered_pages)

    # Figure out the effective page for highlighting
    if is_last_page:
        effective_page = total_pages
    elif using_cursor:
        effective_page = None  # beyond numbered range
    else:
        effective_page = current_page

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/audit.html",
        {
            "request": request,
            "user": user,
            **masq,
            "audit_requests": audit_requests,
            "total": total,
            "page": effective_page,
            "total_pages": total_pages,
            "show_numbered": show_numbered,
            "next_cursor": next_cursor,
            "using_cursor": using_cursor,
            "search": search or "",
            "focus_uuid": request_uuid or "",
            "user_id_filter": user_id_filter or "",
            "model_filter": model_filter or "",
            "status_filter": status_filter or "",
            "start_date": start_date or "",
            "end_date": end_date or "",
            "kind": "requests",
            "audit_kinds": AUDIT_KINDS,
        },
    )


# The two logs reachable from /admin/audit. Web search is a first-class entity
# rather than a row type on `requests`: it is an outbound call to a third
# party, and several searches (admin test, catalog enrichment) have no
# inference request behind them at all.
AUDIT_KINDS = ("requests", "web_search")


def _parse_audit_date(raw: Optional[str], *, end: bool = False):
    """YYYY-MM-DD (or full ISO) -> aware UTC datetime; None when unusable.

    A bare date used as the END bound rolls to the next midnight so the whole
    day is included (the query uses created_at < end).
    """
    raw = (raw or "").strip()
    if not raw:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw, fmt)
            break
        except ValueError:
            continue
    else:
        return None
    if end and len(raw) == 10:
        dt = dt + timedelta(days=1)
    return dt.replace(tzinfo=timezone.utc)


def _web_search_filters(
    *, provider_filter, source_filter, http_status_filter, status_filter,
    user_id_filter, search, start_date, end_date, dlp_action_filter=None,
) -> dict:
    """Normalize raw query params into crud.search_web_search_logs kwargs.

    Shared by the page and the export so a CSV can never disagree with the
    table it was exported from.
    """
    from backend.app.db.crud import WEB_SEARCH_DLP_ACTIONS, WEB_SEARCH_STATUSES

    http_status = None
    if http_status_filter and str(http_status_filter).strip().isdigit():
        http_status = int(str(http_status_filter).strip())
    parsed_user_id = None
    if user_id_filter and str(user_id_filter).strip().isdigit():
        parsed_user_id = int(str(user_id_filter).strip())
    status = (status_filter or "").strip() or None
    if status not in WEB_SEARCH_STATUSES:
        status = None
    dlp_action = (dlp_action_filter or "").strip() or None
    if dlp_action not in WEB_SEARCH_DLP_ACTIONS:
        dlp_action = None
    return {
        "provider": (provider_filter or "").strip() or None,
        "source": (source_filter or "").strip() or None,
        "http_status": http_status,
        "dlp_action": dlp_action,
        "status": status,
        "user_id": parsed_user_id,
        "search_text": (search or "").strip() or None,
        "start_date": _parse_audit_date(start_date),
        "end_date": _parse_audit_date(end_date, end=True),
    }


async def _render_web_search_audit(
    request: Request, user, db: AsyncSession, *,
    provider_filter, source_filter, http_status_filter, status_filter,
    user_id_filter, search, start_date, end_date, page, dlp_action_filter=None,
):
    """Render /admin/audit?kind=web_search — the outbound web-search log."""
    per_page = 50
    current_page = 1
    if page and str(page).isdigit():
        current_page = max(1, int(page))

    filters = _web_search_filters(
        provider_filter=provider_filter, source_filter=source_filter,
        http_status_filter=http_status_filter, status_filter=status_filter,
        user_id_filter=user_id_filter, search=search,
        start_date=start_date, end_date=end_date,
        dlp_action_filter=dlp_action_filter,
    )
    logs, total = await crud.search_web_search_logs(
        db, skip=(current_page - 1) * per_page, limit=per_page, **filters
    )
    total_pages = max(1, (total + per_page - 1) // per_page)
    stats = await crud.get_web_search_stats(db)
    choices = await crud.distinct_web_search_values(db)
    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/audit.html",
        {
            "request": request,
            "user": user,
            **masq,
            "kind": "web_search",
            "audit_kinds": AUDIT_KINDS,
            "web_search_logs": logs,
            "web_search_stats": stats,
            "web_search_choices": choices,
            "total": total,
            "page": current_page,
            "total_pages": total_pages,
            "show_numbered": min(total_pages, 20),
            "using_cursor": False,
            "next_cursor": None,
            "search": search or "",
            "provider_filter": provider_filter or "",
            "source_filter": source_filter or "",
            "http_status_filter": http_status_filter or "",
            "dlp_action_filter": dlp_action_filter or "",
            "status_filter": status_filter or "",
            "user_id_filter": user_id_filter or "",
            "model_filter": "",
            "focus_uuid": "",
            "start_date": start_date or "",
            "end_date": end_date or "",
        },
    )


@dashboard_router.get("/admin/audit/web-search/{search_uuid}/detail")
async def admin_web_search_detail(
    request: Request,
    search_uuid: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Full payloads for one web-search audit row (JSON, for the expand row).

    Kept out of the table itself: the verbatim provider response can be
    hundreds of kilobytes, and rendering fifty of them per page would make the
    audit log unusable.
    """
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)
    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    row = await crud.get_web_search_log_by_uuid(db, search_uuid)
    if not row:
        return JSONResponse({"error": "Not found"}, status_code=404)
    return JSONResponse(_web_search_record(row, include_body=True))


def _web_search_record(row, *, include_body: bool = False) -> dict:
    """One audit row as a JSON-safe dict (shared by detail + export)."""
    rec = {
        "search_uuid": row.search_uuid,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "source": row.source,
        "provider": row.provider,
        "query": row.query,
        "query_original": row.query_original,
        "max_results": row.max_results,
        "status": row.status,
        "http_status": row.http_status,
        "latency_ms": row.latency_ms,
        "result_count": row.result_count,
        "request_url": row.request_url,
        "request_params": row.request_params,
        "request_headers": row.request_headers,
        "response_meta": row.response_meta,
        "results": row.results,
        "error_type": row.error_type,
        "error_message": row.error_message,
        "user_id": row.user_id,
        "user_email": (row.user.email if row.user else None),
        "api_key_id": row.api_key_id,
        "request_id": row.request_id,
        "request_uuid": (row.request.request_uuid if row.request else None),
        "client_ip": row.client_ip,
        "response_truncated": bool(row.response_truncated),
        "dlp_action": row.dlp_action,
        "dlp_detail": row.dlp_detail,
    }
    if include_body:
        rec["response_body"] = row.response_body
    return rec


# Cap on one web-search export. The verbatim provider body makes these rows
# far larger than an inference audit row, so the ceiling is lower.
WEB_SEARCH_EXPORT_MAX_ROWS = 20000


async def _export_web_search_audit(
    db: AsyncSession, *, format: str, include_content: bool,
    provider_filter, source_filter, http_status_filter, status_filter,
    user_id_filter, search, start_date, end_date, dlp_action_filter=None,
):
    """CSV/JSON export of the web-search audit log under the current filters.

    ``include_content`` adds the verbatim provider response body — the same
    opt-in the inference export uses for prompts, and for the same reason: it
    is the bulky, most sensitive column.
    """
    filters = _web_search_filters(
        provider_filter=provider_filter, source_filter=source_filter,
        http_status_filter=http_status_filter, status_filter=status_filter,
        user_id_filter=user_id_filter, search=search,
        start_date=start_date, end_date=end_date,
        dlp_action_filter=dlp_action_filter,
    )
    rows, total = await crud.search_web_search_logs(
        db, skip=0, limit=WEB_SEARCH_EXPORT_MAX_ROWS, **filters
    )
    records = [_web_search_record(r, include_body=include_content) for r in rows]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")

    if (format or "csv").lower() == "json":
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "kind": "web_search",
            "row_count": len(records),
            "total_matched": total,
            "truncated": total > WEB_SEARCH_EXPORT_MAX_ROWS,
            "records": records,
        }
        return Response(
            content=json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="web_search_audit_{stamp}.json"'
            },
        )

    fieldnames = [
        "search_uuid", "created_at", "provider", "source", "status",
        "http_status", "latency_ms", "result_count", "query", "query_original", "request_url",
        "user_id", "user_email", "api_key_id", "request_id", "request_uuid",
        "client_ip", "error_type", "error_message", "response_truncated",
        "dlp_action",
    ]
    if include_content:
        fieldnames.extend(["request_params", "results", "response_meta", "dlp_detail", "response_body"])

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for rec in records:
        row = dict(rec)
        # JSON-encode the structured columns so each stays a single CSV field.
        for col in ("request_params", "request_headers", "results", "response_meta", "dlp_detail"):
            if col in row:
                row[col] = json.dumps(row[col], ensure_ascii=False) if row[col] else ""
        writer.writerow(row)
    return Response(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="web_search_audit_{stamp}.csv"'
        },
    )


@dashboard_router.get("/admin/audit/export")
async def admin_audit_export(
    request: Request,
    format: str = "csv",
    kind: Optional[str] = None,
    provider_filter: Optional[str] = None,
    source_filter: Optional[str] = None,
    http_status_filter: Optional[str] = None,
    dlp_action_filter: Optional[str] = None,
    search: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    status_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_content: bool = False,
    db: AsyncSession = Depends(get_async_db),
):
    """Export audit log as CSV or JSON with current filters."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    if (kind or "").strip().lower() == "web_search":
        return await _export_web_search_audit(
            db, format=format, include_content=include_content,
            provider_filter=provider_filter, source_filter=source_filter,
            http_status_filter=http_status_filter, status_filter=status_filter,
            user_id_filter=user_id_filter, search=search,
            start_date=start_date, end_date=end_date,
            dlp_action_filter=dlp_action_filter,
        )

    from backend.app.db.models import RequestStatus

    # Parse filters
    parsed_user_id: Optional[int] = None
    if user_id_filter and user_id_filter.strip().isdigit():
        parsed_user_id = int(user_id_filter.strip())
    parsed_status = None
    if status_filter:
        try:
            parsed_status = RequestStatus(status_filter)
        except ValueError:
            pass
    parsed_start = None
    parsed_end = None
    if start_date:
        try:
            parsed_start = datetime.fromisoformat(start_date)
        except ValueError:
            pass
    if end_date:
        try:
            parsed_end = datetime.fromisoformat(end_date)
        except ValueError:
            pass

    fieldnames = [
        "request_uuid", "created_at", "user_id", "model", "endpoint",
        "status", "prompt_tokens", "completion_tokens", "total_tokens",
        "total_time_ms", "error_message",
    ]
    if include_content:
        fieldnames.extend(["messages", "prompt", "parameters", "response_content", "finish_reason"])

    def _row(req) -> dict:
        row = {
            "request_uuid": req.request_uuid,
            "created_at": req.created_at.isoformat() if req.created_at else "",
            "user_id": req.user_id,
            "model": req.model,
            "endpoint": req.endpoint,
            "status": req.status.value if req.status else "",
            "prompt_tokens": req.prompt_tokens or 0,
            "completion_tokens": req.completion_tokens or 0,
            "total_tokens": (req.prompt_tokens or 0) + (req.completion_tokens or 0),
            "total_time_ms": req.total_time_ms or "",
            "error_message": req.error_message or "",
        }
        if include_content:
            row["messages"] = json.dumps(req.messages) if req.messages else ""
            row["prompt"] = req.prompt or ""
            row["parameters"] = json.dumps(req.parameters) if req.parameters else ""
            row["response_content"] = req.response.content if req.response else ""
            row["finish_reason"] = req.response.finish_reason if req.response else ""
        return row

    # Stream all matching rows using batched keyset pagination (no row limit)
    if format == "json":
        async def json_stream():
            yield "[\n"
            first = True
            async for req in crud.iter_requests_batched(
                db, user_id=parsed_user_id, model=model_filter,
                status=parsed_status, start_date=parsed_start,
                end_date=parsed_end, search_text=search,
            ):
                if not first:
                    yield ",\n"
                first = False
                yield json.dumps(_row(req), indent=2)
            yield "\n]\n"

        return StreamingResponse(
            json_stream(),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=audit_log.json"},
        )

    # CSV format — stream rows as they're read
    async def csv_stream():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        yield buf.getvalue()

        async for req in crud.iter_requests_batched(
            db, user_id=parsed_user_id, model=model_filter,
            status=parsed_status, start_date=parsed_start,
            end_date=parsed_end, search_text=search,
        ):
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=fieldnames)
            writer.writerow({k: _row(req).get(k, "") for k in fieldnames})
            yield buf.getvalue()

    return StreamingResponse(
        csv_stream(),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=audit_log.csv"},
    )


@dashboard_router.get("/admin/audit/{request_uuid}/detail")
async def admin_audit_detail(
    request: Request,
    request_uuid: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Get request detail with prompt/response content (JSON API for AJAX expand)."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    from sqlalchemy import select
    from sqlalchemy.orm import selectinload
    from backend.app.db.models import Request as RequestModel

    result = await db.execute(
        select(RequestModel)
        .where(RequestModel.request_uuid == request_uuid)
        .options(selectinload(RequestModel.response))
    )
    req = result.scalar_one_or_none()
    if not req:
        return JSONResponse({"error": "Request not found"}, status_code=404)

    detail = {
        "messages": req.messages,
        "prompt": req.prompt,
        "parameters": req.parameters,
        "response_content": req.response.content if req.response else None,
        "finish_reason": req.response.finish_reason if req.response else None,
        "error_message": req.error_message,
    }
    return JSONResponse(detail)


@dashboard_router.get("/admin/admin-audit", response_class=HTMLResponse)
async def admin_admin_audit(
    request: Request,
    action: Optional[str] = None,
    entity_type: Optional[str] = None,
    user_id: Optional[str] = None,
    page: int = 1,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin audit log viewer — tracks all admin actions."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    from sqlalchemy import select, distinct
    from backend.app.db.models import AdminAuditLog, User

    parsed_uid = int(user_id) if user_id and user_id.strip().isdigit() else None
    page_size = 50
    skip = (page - 1) * page_size

    entries, total = await crud.get_admin_audit_log(
        db,
        user_id=parsed_uid,
        action=action,
        entity_type=entity_type,
        skip=skip,
        limit=page_size,
    )

    # Get distinct actions and entity types for filter dropdowns
    actions_result = await db.execute(
        select(distinct(AdminAuditLog.action)).order_by(AdminAuditLog.action)
    )
    actions = [r[0] for r in actions_result.all()]

    entity_types_result = await db.execute(
        select(distinct(AdminAuditLog.entity_type)).order_by(AdminAuditLog.entity_type)
    )
    entity_types = [r[0] for r in entity_types_result.all()]

    # Get admin users for user filter
    admin_users_result = await db.execute(
        select(User).join(User.group).where(User.group.has(is_admin=True)).order_by(User.username)
    )
    admin_users = admin_users_result.scalars().all()

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/admin_audit.html",
        {
            "request": request,
            "user": user,
            **masq,
            "entries": entries,
            "total": total,
            "page": page,
            "page_size": page_size,
            "actions": actions,
            "entity_types": entity_types,
            "admin_users": admin_users,
            "action_filter": action,
            "entity_filter": entity_type,
            "user_filter": user_id,
        },
    )


# Group management routes
@dashboard_router.get("/admin/groups", response_class=HTMLResponse)
async def admin_groups(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin group management."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    groups_with_counts = await crud.get_all_groups_with_counts(db)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/groups.html",
        {
            "request": request,
            "user": user,
            **masq,
            "groups": groups_with_counts,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/groups")
async def create_group(
    request: Request,
    name: str = Form(...),
    display_name: str = Form(...),
    description: Optional[str] = Form(None),
    token_budget: int = Form(100000),
    rpm_limit: int = Form(30),
    scheduler_weight: int = Form(1),
    is_admin: Optional[str] = Form(None),
    is_auditor: Optional[str] = Form(None),
    api_key_expiry_days: int = Form(45),
    max_api_keys: int = Form(16),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new group."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        existing = await crud.get_group_by_name(db, name)
        if existing:
            return RedirectResponse(url="/admin/groups?error=Group+name+already+exists", status_code=302)

        await crud.create_group(
            db,
            name=name,
            display_name=display_name,
            description=description if description else None,
            token_budget=token_budget,
            rpm_limit=rpm_limit,
            scheduler_weight=scheduler_weight,
            is_admin=(is_admin == "on"),
            is_auditor=(is_auditor == "on"),
            api_key_expiry_days=api_key_expiry_days,
            max_api_keys=max_api_keys,
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="group.create",
            entity_type="group", entity_id=name,
            after_value={"display_name": display_name, "token_budget": token_budget},
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(url="/admin/groups?success=created", status_code=302)
    except Exception:
        return RedirectResponse(url="/admin/groups?error=Creation+failed", status_code=302)


@dashboard_router.post("/admin/groups/{group_id}/edit")
async def edit_group(
    request: Request,
    group_id: int,
    display_name: str = Form(...),
    description: Optional[str] = Form(None),
    token_budget: int = Form(100000),
    rpm_limit: int = Form(30),
    scheduler_weight: int = Form(1),
    is_admin: Optional[str] = Form(None),
    is_auditor: Optional[str] = Form(None),
    api_key_expiry_days: int = Form(45),
    max_api_keys: int = Form(16),
    db: AsyncSession = Depends(get_async_db),
):
    """Edit a group."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        await crud.update_group(
            db, group_id,
            display_name=display_name,
            description=description if description else None,
            token_budget=token_budget,
            rpm_limit=rpm_limit,
            scheduler_weight=scheduler_weight,
            is_admin=(is_admin == "on"),
            is_auditor=(is_auditor == "on"),
            api_key_expiry_days=api_key_expiry_days,
            max_api_keys=max_api_keys,
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="group.edit",
            entity_type="group", entity_id=str(group_id),
            after_value={"display_name": display_name, "token_budget": token_budget},
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(url="/admin/groups?success=updated", status_code=302)
    except Exception as e:
        error_msg = str(e).replace(" ", "+")
        return RedirectResponse(url=f"/admin/groups?error={error_msg}", status_code=302)


@dashboard_router.post("/admin/groups/{group_id}/delete")
async def delete_group(
    request: Request,
    group_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a group."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    deleted = await crud.delete_group(db, group_id)
    if deleted:
        await crud.log_admin_action(
            db, user_id=user_id, action="group.delete",
            entity_type="group", entity_id=str(group_id),
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(url="/admin/groups?success=deleted", status_code=302)
    else:
        return RedirectResponse(
            url="/admin/groups?error=Cannot+delete+group+with+active+users", status_code=302
        )


async def _require_dashboard_admin(request: Request, db: AsyncSession):
    """Resolve the session user and require an admin group.

    Returns (user, None) on success or (None, redirect_response) when
    the caller must be bounced.
    """
    user_id = get_session_user_id(request)
    if not user_id:
        return None, RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    # is_active: a deactivated admin's surviving session cookie must not
    # keep working these privileged endpoints.
    if not user or not user.is_active or (not user.group or not user.group.is_admin):
        return None, RedirectResponse(url="/dashboard", status_code=302)
    return user, None


@dashboard_router.post("/admin/users/{user_id}/reset-password")
async def admin_reset_user_password(
    request: Request,
    user_id: int,
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Admin sets a new password on a local account."""
    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce

    detail_url = f"/admin/users/{user_id}"
    target = await crud.get_user_by_id(db, user_id)
    if not target:
        return RedirectResponse(url="/admin/users?error=User+not+found", status_code=302)
    # Gate on the credential, not account_type: a local user in an
    # admin group reports account_type "admin" but still has a password.
    if target.password_hash is None:
        return RedirectResponse(
            url=f"{detail_url}?error=SSO+accounts+have+no+local+password", status_code=302
        )
    if new_password != confirm_password:
        return RedirectResponse(
            url=f"{detail_url}?error=Passwords+do+not+match", status_code=302
        )
    if len(new_password) < 8:
        return RedirectResponse(
            url=f"{detail_url}?error=Password+must+be+at+least+8+characters", status_code=302
        )

    from backend.app.security.password_hash import hash_password

    target.password_hash = hash_password(new_password)
    await crud.log_admin_action(
        db, user_id=admin.id, action="user.password_reset",
        entity_type="user", entity_id=str(user_id),
        after_value={"username": target.username},
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(url=f"{detail_url}?success=password+reset", status_code=302)


@dashboard_router.post("/admin/users/{user_id}/set-active")
async def admin_set_user_active(
    request: Request,
    user_id: int,
    active: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Admin activates or deactivates an account.

    Deactivation immediately disables all the user's API keys (auth
    re-checks is_active per request); reactivation restores them.
    """
    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce

    detail_url = f"/admin/users/{user_id}"
    make_active = active == "1"
    if user_id == admin.id and not make_active:
        return RedirectResponse(
            url=f"{detail_url}?error=Cannot+deactivate+your+own+account", status_code=302
        )

    target = await crud.get_user_by_id(db, user_id)
    if not target:
        return RedirectResponse(url="/admin/users?error=User+not+found", status_code=302)

    before = target.is_active
    target.is_active = make_active
    await crud.log_admin_action(
        db, user_id=admin.id,
        action="user.activate" if make_active else "user.deactivate",
        entity_type="user", entity_id=str(user_id),
        before_value={"is_active": before},
        after_value={"is_active": make_active},
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(
        url=f"{detail_url}?success={'activated' if make_active else 'deactivated'}",
        status_code=302,
    )


@dashboard_router.post("/admin/users/{user_id}/delete")
async def admin_delete_user(
    request: Request,
    user_id: int,
    confirm_username: str = Form(...),
    db: AsyncSession = Depends(get_async_db),
):
    """Admin hard-deletes a user after typing the username to confirm.

    Server-side verification: the typed username must match exactly.
    Self-deletion is blocked. Content that must survive (blog posts,
    email log, admin audit trail) is detached, everything else is
    removed — see crud.delete_user.
    """
    from sqlalchemy.exc import IntegrityError

    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce

    detail_url = f"/admin/users/{user_id}"
    if user_id == admin.id:
        return RedirectResponse(
            url=f"{detail_url}?error=Cannot+delete+your+own+account", status_code=302
        )

    target = await crud.get_user_by_id(db, user_id)
    if not target:
        return RedirectResponse(url="/admin/users?error=User+not+found", status_code=302)
    if confirm_username != target.username:
        return RedirectResponse(
            url=f"{detail_url}?error=Username+confirmation+did+not+match", status_code=302
        )

    username, email = target.username, target.email
    try:
        deleted = await crud.delete_user(db, user_id)
    except IntegrityError:
        # Never echo DB error text — DBAPIError messages embed
        # statement parameters.
        await db.rollback()
        logger.exception("user_delete_integrity_error", target_user_id=user_id)
        return RedirectResponse(
            url=f"{detail_url}?error=User+has+dependent+records+that+could+not+be+removed",
            status_code=302,
        )
    if not deleted:
        return RedirectResponse(
            url=f"{detail_url}?error=Delete+failed", status_code=302
        )

    await crud.log_admin_action(
        db, user_id=admin.id, action="user.delete",
        entity_type="user", entity_id=str(user_id),
        before_value={"username": username, "email": email},
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(url="/admin/users?success=User+deleted", status_code=302)


# User detail route
@dashboard_router.get("/admin/users/{user_id}", response_class=HTMLResponse)
async def admin_user_detail(
    request: Request,
    user_id: int,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin user detail page."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    admin_user = await crud.get_user_by_id(db, session_user_id)
    if not admin_user or (not admin_user.group or not admin_user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    stats = await crud.get_user_with_stats(db, user_id)
    if not stats:
        return RedirectResponse(url="/admin/users", status_code=302)

    monthly_usage = await crud.get_user_monthly_usage(db, user_id)
    groups = await crud.get_all_groups(db)
    recent_ips = await crud.get_user_recent_ips(db, user_id, days=90)

    masq = await _admin_masquerade_context(request, admin_user, db)
    return templates.TemplateResponse(
        "admin/user_detail.html",
        {
            "request": request,
            "user": admin_user,
            **masq,
            "detail_user": stats["user"],
            "stats": stats,
            # The budget the user actually gets (override, else group) and
            # where it comes from — the card used to read the group budget
            # straight off the template and showed "Unlimited" for a user
            # whose override had capped them at 10 tokens.
            "effective_budget": effective_token_budget(stats["user"], stats.get("quota")),
            "budget_source": budget_source(stats["user"], stats.get("quota")),
            "monthly_usage": monthly_usage,
            "groups": groups,
            "recent_ips": recent_ips,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/users/{user_id}/edit")
async def edit_user(
    request: Request,
    user_id: int,
    group_id: int = Form(...),
    full_name: Optional[str] = Form(None),
    college: Optional[str] = Form(None),
    department: Optional[str] = Form(None),
    intended_use: Optional[str] = Form(None),
    rpm_limit: Optional[int] = Form(None),
    weight_override: Optional[str] = Form(None),
    token_budget_override: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Edit user profile and quota."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    admin_user = await crud.get_user_by_id(db, session_user_id)
    if not admin_user or (not admin_user.group or not admin_user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    try:
        # Update user fields
        await crud.update_user(
            db, user_id,
            group_id=group_id,
            full_name=full_name if full_name else None,
            college=college if college else None,
            department=department if department else None,
            intended_use=intended_use if intended_use else None,
        )

        # Update quota if provided
        quota = await crud.get_user_quota(db, user_id)
        previous_override = quota.token_budget_override if quota else None
        if quota:
            if rpm_limit is not None:
                quota.rpm_limit = rpm_limit
            quota.weight_override = int(weight_override) if weight_override and weight_override.strip() else None
            # Blank inherits the group budget (NULL), 0 is unlimited, else the
            # budget in tokens. Validated loudly: a bad value redirects with
            # the message rather than saving something else.
            quota.token_budget_override = parse_budget_override(token_budget_override)
            await db.flush()

        await crud.log_admin_action(
            db, user_id=session_user_id, action="user.edit",
            entity_type="user", entity_id=str(user_id),
            before_value={"token_budget_override": previous_override},
            after_value={
                "group_id": group_id, "full_name": full_name,
                "token_budget_override": quota.token_budget_override if quota else None,
            },
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(url=f"/admin/users/{user_id}?success=updated", status_code=302)
    except Exception as e:
        error_msg = str(e).replace(" ", "+")
        return RedirectResponse(url=f"/admin/users/{user_id}?error={error_msg}", status_code=302)


@dashboard_router.post("/admin/users/create")
async def create_local_user(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    group_id: int = Form(...),
    full_name: Optional[str] = Form(None),
    college: Optional[str] = Form(None),
    department: Optional[str] = Form(None),
    intended_use: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a local (username/password) user account from the admin dashboard."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    admin_user = await crud.get_user_by_id(db, session_user_id)
    if not admin_user or not admin_user.group or not admin_user.group.is_admin:
        return RedirectResponse(url="/dashboard", status_code=302)

    def _reject(msg: str) -> RedirectResponse:
        return RedirectResponse(url=f"/admin/users?error={quote_plus(msg)}", status_code=302)

    username = username.strip()
    email = email.strip()
    if not username or not email:
        return _reject("Username and email are required")
    if len(username) > 100 or len(email) > 255:
        return _reject("Username or email is too long")
    if len(password) < 8:
        return _reject("Password must be at least 8 characters")

    group = await crud.get_group_by_id(db, group_id)
    if not group:
        return _reject("Selected group not found")
    if await crud.get_user_by_username(db, username):
        return _reject(f"Username '{username}' already exists")
    if await crud.get_user_by_email(db, email):
        return _reject(f"Email '{email}' already exists")

    try:
        new_user = await crud.create_user(
            db,
            username=username,
            email=email,
            password_hash=hash_password(password),
            group_id=group.id,
            full_name=full_name.strip() if full_name and full_name.strip() else None,
            college=college.strip() if college and college.strip() else None,
            department=department.strip() if department and department.strip() else None,
            intended_use=intended_use.strip() if intended_use and intended_use.strip() else None,
        )
        # Created in MindRouter by an administrator: a MindRouter account, not
        # one that exists only through an app (bulk-email audiences, migration 088).
        new_user.last_direct_login_at = datetime.now(timezone.utc)
        await crud.create_quota(db, user_id=new_user.id, rpm_limit=group.rpm_limit)
        await crud.log_admin_action(
            db, user_id=session_user_id, action="user.create",
            entity_type="user", entity_id=str(new_user.id),
            after_value={
                "username": new_user.username,
                "email": new_user.email,
                "group_id": group.id,
                "account_type": "local",
            },
            ip_address=get_client_ip(request),
        )
        await db.commit()
    except IntegrityError:
        # Duplicate slipped past the pre-checks (concurrent submit). Never echo
        # DB exception text — it embeds the INSERT parameters, incl. the hash.
        await db.rollback()
        return _reject(f"Username '{username}' or email '{email}' already exists")
    except Exception:
        await db.rollback()
        logger.exception("local_user_create_failed", admin_id=session_user_id, username=username)
        return _reject("Failed to create user due to an internal error")

    logger.info(
        "local_user_created_by_admin",
        admin_id=session_user_id,
        user_id=new_user.id,
        username=new_user.username,
        group=group.name,
    )
    return RedirectResponse(url=f"/admin/users/{int(new_user.id)}?success=created", status_code=302)


# ---------------------------------------------------------------------------
# Admin Masquerade
# ---------------------------------------------------------------------------

@dashboard_router.post("/admin/masquerade/stop")
async def admin_masquerade_stop(request: Request):
    """Stop masquerading and return to admin view."""
    user_id = get_session_user_id(request)
    logger.info("masquerade_stop", admin_user_id=user_id)
    if user_id:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="masquerade.stop",
                entity_type="user",
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
    response = RedirectResponse(url="/admin/users", status_code=302)
    response.delete_cookie(key=_MASQUERADE_COOKIE)
    return response


@dashboard_router.post("/admin/masquerade/{target_user_id}")
async def admin_masquerade_start(
    request: Request,
    target_user_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Start masquerading as the target user (admin only)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    admin_user = await crud.get_user_by_id(db, user_id)
    if not admin_user or not admin_user.group or not admin_user.group.is_admin:
        return RedirectResponse(url="/dashboard", status_code=302)

    # Verify target user exists
    target = await crud.get_user_by_id(db, target_user_id)
    if not target:
        return RedirectResponse(url="/admin/users?error=User+not+found", status_code=302)

    logger.info("masquerade_start", admin_user_id=user_id, target_user_id=target_user_id)

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db, user_id=user_id, action="masquerade.start",
            entity_type="user", entity_id=str(target_user_id),
            ip_address=get_client_ip(request),
        )
        await audit_db.commit()

    ser = _get_masquerade_serializer()
    signed = ser.dumps(target_user_id)
    response = RedirectResponse(url="/dashboard", status_code=302)
    _settings = get_settings()
    response.set_cookie(
        key=_MASQUERADE_COOKIE,
        value=signed,
        httponly=_settings.session_cookie_httponly,
        samesite=_settings.session_cookie_samesite,
        secure=_settings.session_cookie_secure,
        max_age=86400,  # 24h
    )
    return response


# API Keys listing route
@dashboard_router.get("/admin/api-keys", response_class=HTMLResponse)
async def admin_api_keys(
    request: Request,
    search: Optional[str] = None,
    key_status: Optional[str] = None,
    type_filter: Optional[str] = None,
    sort: Optional[str] = None,
    dir: Optional[str] = None,
    page: int = 1,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin API key listing with sort and IP tracking."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    per_page = 50
    skip = (page - 1) * per_page
    sort_dir = dir if dir in ("asc", "desc") else "desc"
    keys, total = await crud.get_all_api_keys(
        db, skip=skip, limit=per_page, search=search, status_filter=key_status,
        sort_by=sort, sort_dir=sort_dir, type_filter=type_filter,
    )
    total_pages = max(1, (total + per_page - 1) // per_page)

    # Fetch last IP for each key on this page
    key_ids = [k.id for k in keys]
    key_last_ips = await crud.get_api_key_last_ips_batch(db, key_ids)

    # Fetch all active service keys for the dedicated section (with their request history)
    service_keys, _ = await crud.get_all_api_keys(
        db, skip=0, limit=200, type_filter="service",
        sort_by="created", sort_dir="desc",
    )
    service_key_ids = [k.id for k in service_keys]
    service_last_ips = await crud.get_api_key_last_ips_batch(db, service_key_ids)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/api_keys.html",
        {
            "request": request,
            "user": user,
            **masq,
            "api_keys": keys,
            "service_keys": service_keys,
            "service_last_ips": service_last_ips,
            "total": total,
            "page": page,
            "total_pages": total_pages,
            "search": search or "",
            "key_status": key_status or "",
            "type_filter": type_filter or "",
            "sort": sort or "",
            "dir": sort_dir,
            "key_last_ips": key_last_ips,
            "now_utc": datetime.now(timezone.utc),
            "success": success,
            "error": error,
            **(await _api_key_maintenance_context(db)),
        },
    )


async def _api_key_maintenance_context(db: AsyncSession) -> dict:
    """Values for the API key maintenance settings card + a live status count."""
    from backend.app.core.telemetry.registry import BackendRegistry
    from backend.app.db.models import ApiKey, ApiKeyStatus
    from sqlalchemy import func, select

    interval = await crud.get_config_json(
        db, "apikey.maintenance.interval_seconds",
        BackendRegistry.API_KEY_MAINT_DEFAULT_INTERVAL,
    )
    grace = await crud.get_config_json(
        db, "apikey.maintenance.prune_grace_days",
        BackendRegistry.API_KEY_MAINT_DEFAULT_GRACE_DAYS,
    )
    now = datetime.now(timezone.utc)
    counts_result = await db.execute(
        select(ApiKey.status, func.count(ApiKey.id)).group_by(ApiKey.status)
    )
    counts = {status.value: n for status, n in counts_result.all()}
    overdue_result = await db.execute(
        select(func.count(ApiKey.id)).where(
            ApiKey.is_service.is_(False),
            ApiKey.status == ApiKeyStatus.ACTIVE,
            ApiKey.expires_at.isnot(None),
            ApiKey.expires_at < now,
        )
    )
    from backend.app.services.api_key_reminders import load_reminder_config
    rcfg = await load_reminder_config(db)
    return {
        "km_interval_seconds": interval,
        "km_prune_grace_days": grace,
        "km_interval_min": BackendRegistry.API_KEY_MAINT_MIN_INTERVAL,
        "km_interval_max": BackendRegistry.API_KEY_MAINT_MAX_INTERVAL,
        "km_count_active": counts.get("active", 0),
        "km_count_expired": counts.get("expired", 0),
        "km_count_revoked": counts.get("revoked", 0),
        "km_overdue_unswept": overdue_result.scalar() or 0,
        "rem_enabled": rcfg["enabled"],
        "rem_early_days": rcfg["early_days"],
        "rem_urgent_days": rcfg["urgent_days"],
        "rem_test_recipient": rcfg["test_recipient"],
    }


@dashboard_router.post("/admin/api-keys/maintenance")
async def admin_api_key_maintenance(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Save API key maintenance settings, or run a maintenance pass now."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.core.telemetry.registry import BackendRegistry, get_registry

    form = await request.form()
    action = form.get("action")

    if action == "run_now":
        try:
            summary = await get_registry().run_api_key_maintenance()
        except Exception:
            logger.exception("api_key_maintenance_run_now_failed")
            return RedirectResponse(url="/admin/api-keys?error=Maintenance+run+failed", status_code=302)
        rem = summary.get("reminders") or {}
        rem_txt = ""
        if rem.get("early_users") or rem.get("urgent_users"):
            rem_txt = (
                f"; reminders: {rem.get('urgent_users', 0)} urgent + "
                f"{rem.get('early_users', 0)} early emails"
            )
        msg = (
            f"Maintenance ran: {summary['marked_expired']} marked expired, "
            f"{summary['deleted_unreferenced']} unreferenced keys pruned{rem_txt}"
        )
        return RedirectResponse(url=f"/admin/api-keys?success={quote_plus(msg)}", status_code=302)

    if action == "save_reminders":
        rem_enabled = form.get("reminders_enabled") == "on"
        try:
            early = int(form.get("early_days", 10))
            urgent = int(form.get("urgent_days", 2))
        except (TypeError, ValueError):
            return RedirectResponse(url="/admin/api-keys?error=Reminder+days+must+be+whole+numbers", status_code=302)
        if not (1 <= early <= 365):
            return RedirectResponse(url="/admin/api-keys?error=Early+warning+must+be+1-365+days", status_code=302)
        if not (0 <= urgent < early):
            return RedirectResponse(url="/admin/api-keys?error=Urgent+warning+must+be+0+and+below+the+early+value", status_code=302)
        test_to = (form.get("test_recipient") or "").strip()
        if test_to and ("\n" in test_to or "\r" in test_to or "@" not in test_to):
            return RedirectResponse(url="/admin/api-keys?error=Test+recipient+is+not+a+valid+email", status_code=302)
        await crud.set_config(db, "apikey.reminders.enabled", rem_enabled)
        await crud.set_config(db, "apikey.reminders.early_days", early)
        await crud.set_config(db, "apikey.reminders.urgent_days", urgent)
        await crud.set_config(db, "apikey.reminders.test_recipient", test_to)
        await crud.log_admin_action(
            db, user_id=user_id, action="apikey.reminders_config",
            entity_type="config",
            after_value={"enabled": rem_enabled, "early_days": early, "urgent_days": urgent},
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(url="/admin/api-keys?success=Reminder+settings+saved", status_code=302)

    if action in ("test_early", "test_urgent"):
        from backend.app.services.api_key_reminders import send_test_reminder
        test_to = (form.get("test_recipient") or "").strip()
        if not test_to:
            test_to = await crud.get_config_json(db, "apikey.reminders.test_recipient", "")
        tier = "urgent" if action == "test_urgent" else "early"
        err = await send_test_reminder(db, test_to, tier=tier)
        if err:
            return RedirectResponse(url=f"/admin/api-keys?error={quote_plus(err)}", status_code=302)
        return RedirectResponse(
            url=f"/admin/api-keys?success={quote_plus(f'Test {tier} reminder sent to {test_to}')}",
            status_code=302,
        )

    try:
        interval = int(form.get("interval_seconds", BackendRegistry.API_KEY_MAINT_DEFAULT_INTERVAL))
    except (TypeError, ValueError):
        return RedirectResponse(url="/admin/api-keys?error=Interval+must+be+a+whole+number", status_code=302)
    if not (BackendRegistry.API_KEY_MAINT_MIN_INTERVAL <= interval <= BackendRegistry.API_KEY_MAINT_MAX_INTERVAL):
        return RedirectResponse(
            url=f"/admin/api-keys?error=Interval+must+be+{BackendRegistry.API_KEY_MAINT_MIN_INTERVAL}"
                f"-{BackendRegistry.API_KEY_MAINT_MAX_INTERVAL}+seconds",
            status_code=302,
        )
    try:
        grace = int(form.get("prune_grace_days", BackendRegistry.API_KEY_MAINT_DEFAULT_GRACE_DAYS))
    except (TypeError, ValueError):
        return RedirectResponse(url="/admin/api-keys?error=Grace+must+be+a+whole+number", status_code=302)
    if grace < 0 or grace > 3650:
        return RedirectResponse(url="/admin/api-keys?error=Grace+must+be+0+(never+delete)+to+3650+days", status_code=302)

    await crud.set_config(db, "apikey.maintenance.interval_seconds", interval)
    await crud.set_config(db, "apikey.maintenance.prune_grace_days", grace)
    await crud.log_admin_action(
        db, user_id=user_id, action="apikey.maintenance_config",
        entity_type="config",
        after_value={"interval_seconds": interval, "prune_grace_days": grace},
        ip_address=get_client_ip(request),
    )
    await db.commit()
    return RedirectResponse(url="/admin/api-keys?success=Maintenance+settings+saved", status_code=302)


# ---------------------------------------------------------------------------
# Admin Conversation Viewer
# ---------------------------------------------------------------------------

@dashboard_router.get("/admin/conversations", response_class=HTMLResponse)
async def admin_conversations(
    request: Request,
    search: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    page: int = 1,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin conversation list with search, filter, and pagination."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    parsed_uid = int(user_id_filter) if user_id_filter and user_id_filter.strip().isdigit() else None
    per_page = 50
    skip = (page - 1) * per_page

    # Parse dates
    parsed_start = None
    parsed_end = None
    if start_date:
        try:
            parsed_start = datetime.fromisoformat(start_date)
        except ValueError:
            pass
    if end_date:
        try:
            parsed_end = datetime.fromisoformat(end_date)
        except ValueError:
            pass

    conversations, total = await chat_crud.search_conversations_admin(
        db,
        user_id=parsed_uid,
        model=model_filter,
        search_text=search,
        start_date=parsed_start,
        end_date=parsed_end,
        skip=skip,
        limit=per_page,
    )
    total_pages = max(1, (total + per_page - 1) // per_page)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/conversations.html",
        {
            "request": request,
            "user": user,
            **masq,
            "conversations": conversations,
            "total": total,
            "page": page,
            "total_pages": total_pages,
            "search": search or "",
            "user_id_filter": user_id_filter or "",
            "model_filter": model_filter or "",
            "start_date": start_date or "",
            "end_date": end_date or "",
        },
    )


@dashboard_router.get("/admin/conversations/{conversation_id}/messages")
async def admin_conversation_messages(
    request: Request,
    conversation_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Get conversation messages (JSON API for AJAX expand/reveal)."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return JSONResponse({"error": "Not authenticated"}, status_code=401)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return JSONResponse({"error": "Forbidden"}, status_code=403)

    messages = await chat_crud.get_conversation_messages_admin(db, conversation_id)
    if messages is None:
        return JSONResponse({"error": "Conversation not found"}, status_code=404)

    return JSONResponse({"messages": messages})


# ---------------------------------------------------------------------------
# Admin Conversation Export
# ---------------------------------------------------------------------------

@dashboard_router.get("/admin/conversations/export")
async def admin_conversations_export(
    request: Request,
    format: str = "csv",
    search: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_content: bool = False,
    db: AsyncSession = Depends(get_async_db),
):
    """Export conversations as CSV or JSON."""
    session_user_id = get_session_user_id(request)
    if not session_user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, session_user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    parsed_uid = int(user_id_filter) if user_id_filter and user_id_filter.strip().isdigit() else None

    # Parse dates
    parsed_start = None
    parsed_end = None
    if start_date:
        try:
            parsed_start = datetime.fromisoformat(start_date)
        except ValueError:
            pass
    if end_date:
        try:
            parsed_end = datetime.fromisoformat(end_date)
        except ValueError:
            pass

    conversations, _ = await chat_crud.search_conversations_admin(
        db,
        user_id=parsed_uid,
        model=model_filter,
        search_text=search,
        start_date=parsed_start,
        end_date=parsed_end,
        skip=0,
        limit=10000,
    )

    # Enrich with messages if requested
    if include_content:
        for conv in conversations:
            msgs = await chat_crud.get_conversation_messages_admin(db, conv["id"])
            conv["messages"] = msgs or []

    if format == "json":
        # Serialize datetimes
        def default_serializer(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            return str(obj)

        content = json.dumps(conversations, default=default_serializer, indent=2)
        return StreamingResponse(
            io.BytesIO(content.encode()),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=conversations.json"},
        )

    # CSV format
    output = io.StringIO()
    fieldnames = ["id", "user_id", "username", "title", "model", "message_count", "created_at", "updated_at"]
    if include_content:
        fieldnames.append("messages")
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for conv in conversations:
        row = {k: conv.get(k, "") for k in fieldnames}
        if "created_at" in row and hasattr(row["created_at"], "isoformat"):
            row["created_at"] = row["created_at"].isoformat()
        if "updated_at" in row and hasattr(row["updated_at"], "isoformat"):
            row["updated_at"] = row["updated_at"].isoformat()
        if include_content and "messages" in row:
            row["messages"] = json.dumps(row["messages"], default=str)
        writer.writerow(row)

    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=conversations.csv"},
    )


@dashboard_router.get("/api/admin/conversations/export")
async def api_admin_conversations_export(
    request: Request,
    search: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    model_filter: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    include_content: bool = True,
    db: AsyncSession = Depends(get_async_db),
):
    """Bulk API export endpoint for programmatic access (JSON with content)."""
    return await admin_conversations_export(
        request=request,
        format="json",
        search=search,
        user_id_filter=user_id_filter,
        model_filter=model_filter,
        start_date=start_date,
        end_date=end_date,
        include_content=include_content,
        db=db,
    )


# ---------------------------------------------------------------------------
# Admin Chat Config
# ---------------------------------------------------------------------------

@dashboard_router.get("/admin/chat-config", response_class=HTMLResponse)
async def admin_chat_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin chat configuration page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get distinct model names from healthy backends. This list exists to
    # pick core/default CHAT models, so exclude everything that can't chat
    # (embedding/reranking/image/video/voice); the name heuristic still
    # covers embed models whose modality is NULL (filter fails open there).
    from backend.app.api.models_api import is_chat_model

    registry = get_registry()
    backends = await registry.get_healthy_backends()
    available_models = set()
    for backend in backends:
        backend_models = await registry.get_backend_models(backend.id)
        for m in backend_models:
            if is_chat_model(m) and "embed" not in m.name.lower():
                available_models.add(m.name)

    core_models = await crud.get_config_json(db, "chat.core_models", [])
    default_model = await crud.get_config_json(db, "chat.default_model", None)
    system_prompt = await crud.get_config_json(db, "chat.system_prompt", None)
    chat_max_tokens = await crud.get_config_json(db, "chat.max_tokens", 16384)
    chat_temperature = await crud.get_config_json(db, "chat.temperature", None)
    chat_think = await crud.get_config_json(db, "chat.think", None)

    # Chat notice (shown to users on entering chat)
    notice_enabled = await crud.get_config_json(db, "chat.notice_enabled", False)
    notice_title = await crud.get_config_json(db, "chat.notice_title", "") or ""
    notice_html = await crud.get_config_json(db, "chat.notice_html", "") or ""
    notice_link_url = await crud.get_config_json(db, "chat.notice_link_url", "") or ""
    notice_link_text = await crud.get_config_json(db, "chat.notice_link_text", "") or ""
    notice_show_once = await crud.get_config_json(db, "chat.notice_show_once", True)

    # Voice settings (chat-specific)
    tts_enabled = await crud.get_config_json(db, "voice.tts_enabled", False)
    tts_provider = await crud.get_config_json(db, "voice.tts_provider", "kokoro")
    tts_voice = await crud.get_config_json(db, "voice.tts_voice", "af_heart")
    tts_speed = await crud.get_config_json(db, "voice.tts_speed", 1.0)
    stt_enabled = await crud.get_config_json(db, "voice.stt_enabled", False)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/chat_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "available_models": sorted(available_models),
            "core_models": core_models,
            "default_model": default_model,
            "system_prompt": system_prompt,
            "chat_max_tokens": chat_max_tokens,
            "chat_temperature": chat_temperature,
            "chat_think": chat_think,
            "notice_enabled": notice_enabled,
            "notice_title": notice_title,
            "notice_html": notice_html,
            "notice_link_url": notice_link_url,
            "notice_link_text": notice_link_text,
            "notice_show_once": notice_show_once,
            "tts_enabled": tts_enabled,
            "tts_provider": tts_provider,
            "tts_voice": tts_voice,
            "tts_speed": tts_speed,
            "stt_enabled": stt_enabled,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/chat-config")
async def admin_chat_config_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle chat config form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action")

    _ip = get_client_ip(request)

    if action == "save_chat_notice":
        # Admin-authored HTML, rendered as-is in the chat modal — the same
        # trust model as the site-wide use agreement. Only full admins reach
        # this handler.
        n_enabled = form.get("notice_enabled") == "on"
        n_title = (form.get("notice_title") or "").strip()
        n_html = (form.get("notice_html") or "").strip()
        n_url = (form.get("notice_link_url") or "").strip()
        n_text = (form.get("notice_link_text") or "").strip()
        n_once = form.get("notice_show_once") == "on"

        # A link URL must be http(s) or site-relative: an admin typo like
        # "javascript:..." would otherwise become a live script handle.
        if n_url and not (
            n_url.startswith("https://")
            or n_url.startswith("http://")
            or n_url.startswith("/")
        ):
            return RedirectResponse(
                url="/admin/chat-config?error=Link+URL+must+start+with+https%3A%2F%2F%2C+http%3A%2F%2F+or+%2F",
                status_code=302,
            )

        await crud.set_config(db, "chat.notice_enabled", n_enabled)
        await crud.set_config(db, "chat.notice_title", n_title)
        await crud.set_config(db, "chat.notice_html", n_html)
        await crud.set_config(db, "chat.notice_link_url", n_url)
        await crud.set_config(db, "chat.notice_link_text", n_text)
        await crud.set_config(db, "chat.notice_show_once", n_once)
        # Bump the version so an edited notice reappears for people who
        # already dismissed the previous wording.
        _ver = await crud.get_config_json(db, "chat.notice_version", 1)
        try:
            _ver = int(_ver) + 1
        except (TypeError, ValueError):
            _ver = 1
        await crud.set_config(db, "chat.notice_version", _ver)

        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.save_chat_notice",
            entity_type="config",
            after_value={
                "enabled": n_enabled,
                "show_once": n_once,
                "link_url": n_url,
                "version": _ver,
            },
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=notice_updated", status_code=302)

    if action == "set_default":
        default_model = form.get("default_model", "")
        await crud.set_config(db, "chat.default_model", default_model if default_model else None)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_default",
            entity_type="config", detail=f"default_model={default_model}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=default_updated", status_code=302)

    elif action == "set_core_models":
        selected = form.getlist("core_models")
        await crud.set_config(db, "chat.core_models", selected)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_core_models",
            entity_type="config", after_value={"core_models": selected}, ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=core_updated", status_code=302)

    elif action == "set_system_prompt":
        prompt_text = form.get("system_prompt", "").strip()
        if prompt_text:
            await crud.set_config(db, "chat.system_prompt", prompt_text)
        else:
            # Blank = remove override, revert to built-in default
            await crud.set_config(db, "chat.system_prompt", None)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_system_prompt",
            entity_type="config", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=system_prompt_updated", status_code=302)

    elif action == "reset_system_prompt":
        await crud.set_config(db, "chat.system_prompt", None)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.reset_system_prompt",
            entity_type="config", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=system_prompt_reset", status_code=302)

    elif action == "set_max_tokens":
        try:
            val = int(form.get("max_tokens", "16384"))
            val = max(256, min(131072, val))
        except (ValueError, TypeError):
            val = 16384
        await crud.set_config(db, "chat.max_tokens", val)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_max_tokens",
            entity_type="config", detail=f"max_tokens={val}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=max_tokens_updated", status_code=302)

    elif action == "set_temperature":
        temp_str = form.get("temperature", "").strip()
        if temp_str:
            try:
                temp_val = float(temp_str)
                temp_val = max(0.0, min(2.0, temp_val))
            except (ValueError, TypeError):
                return RedirectResponse(url="/admin/chat-config?error=Invalid+temperature+value", status_code=302)
            await crud.set_config(db, "chat.temperature", temp_val)
        else:
            await crud.set_config(db, "chat.temperature", None)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_temperature",
            entity_type="config", detail=f"temperature={temp_str}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=temperature_updated", status_code=302)

    elif action == "set_think":
        think_str = form.get("think", "").strip()
        if think_str == "true":
            think_val = True
        elif think_str == "false":
            think_val = False
        elif think_str in ("low", "medium", "high"):
            think_val = think_str
        else:
            think_val = None
        await crud.set_config(db, "chat.think", think_val)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.set_think",
            entity_type="config", detail=f"think={think_val}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=think_updated", status_code=302)

    elif action == "save_chat_tts":
        tts_enabled = form.get("tts_enabled") == "on"
        tts_provider = form.get("tts_provider", "kokoro")
        tts_voice = form.get("tts_voice", "").strip() or "af_heart"
        try:
            tts_speed = float(form.get("tts_speed", "1.0"))
            tts_speed = max(0.5, min(2.0, tts_speed))
        except (ValueError, TypeError):
            tts_speed = 1.0
        await crud.set_config(db, "voice.tts_enabled", tts_enabled)
        await crud.set_config(db, "voice.tts_provider", tts_provider)
        await crud.set_config(db, "voice.tts_voice", tts_voice)
        await crud.set_config(db, "voice.tts_speed", tts_speed)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.save_tts",
            entity_type="config",
            after_value={"tts_enabled": tts_enabled, "tts_provider": tts_provider, "tts_voice": tts_voice},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=voice_tts_updated", status_code=302)

    elif action == "save_chat_stt":
        stt_enabled = form.get("stt_enabled") == "on"
        await crud.set_config(db, "voice.stt_enabled", stt_enabled)
        await crud.log_admin_action(
            db, user_id=user_id, action="chat_config.save_stt",
            entity_type="config", detail=f"stt_enabled={stt_enabled}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/chat-config?success=voice_stt_updated", status_code=302)

    return RedirectResponse(url="/admin/chat-config?error=Unknown+action", status_code=302)


# ---------------------------------------------------------------------------
# Admin Voice Config (TTS / STT)
# ---------------------------------------------------------------------------


@dashboard_router.get("/admin/voice-config")
async def admin_voice_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin voice configuration page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    tts_url = await crud.get_config_json(db, "voice.tts_url", None)
    tts_api_key = await crud.get_config_json(db, "voice.tts_api_key", None)
    tts_voices = await crud.get_config_json(db, "voice_api.tts_voices", "af_heart\naf_bella\nam_adam\nam_michael")
    default_voice = await crud.get_config_json(db, "voice_api.default_voice", "af_heart")
    stt_url = await crud.get_config_json(db, "voice.stt_url", None)
    stt_api_key = await crud.get_config_json(db, "voice.stt_api_key", None)
    stt_model = await crud.get_config_json(db, "voice.stt_model", "whisper-large-v3-turbo")
    tts_quota_tokens = await crud.get_config_json(db, "voice_api.tts_quota_tokens", 100)
    stt_quota_tokens = await crud.get_config_json(db, "voice_api.stt_quota_tokens", 200)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/voice_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "tts_url": tts_url,
            "tts_api_key": tts_api_key,
            "tts_voices": tts_voices,
            "default_voice": default_voice,
            "stt_url": stt_url,
            "stt_api_key": stt_api_key,
            "stt_model": stt_model,
            "tts_quota_tokens": tts_quota_tokens,
            "stt_quota_tokens": stt_quota_tokens,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/voice-config")
async def admin_voice_config_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle voice config form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action")

    _ip = get_client_ip(request)

    if action == "save_voice_tts_backend":
        tts_url = form.get("tts_url", "").strip() or None
        tts_api_key = form.get("tts_api_key", "").strip()
        tts_voices = form.get("tts_voices", "").strip()
        default_voice = form.get("default_voice", "").strip() or "af_heart"

        await crud.set_config(db, "voice.tts_url", tts_url)
        # The form no longer round-trips the key (it would be readable in page
        # source), so blank means "keep current" — matching the enrichment-key
        # field on /admin/settings.  Use the Clear button to remove one.
        if tts_api_key:
            await crud.set_config(db, "voice.tts_api_key", tts_api_key)
        elif form.get("clear_tts_api_key") == "on":
            await crud.set_config(db, "voice.tts_api_key", None)
        await crud.set_config(db, "voice_api.tts_voices", tts_voices)
        await crud.set_config(db, "voice_api.default_voice", default_voice)
        await crud.log_admin_action(
            db, user_id=user_id, action="voice_config.save_tts_backend",
            entity_type="config", after_value={"tts_url": tts_url, "default_voice": default_voice},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/voice-config?success=tts_backend_updated", status_code=302)

    elif action == "save_voice_stt_backend":
        stt_url = form.get("stt_url", "").strip() or None
        stt_api_key = form.get("stt_api_key", "").strip()
        stt_model = form.get("stt_model", "").strip() or "whisper-large-v3-turbo"

        await crud.set_config(db, "voice.stt_url", stt_url)
        # Blank = keep current; see the TTS branch above.
        if stt_api_key:
            await crud.set_config(db, "voice.stt_api_key", stt_api_key)
        elif form.get("clear_stt_api_key") == "on":
            await crud.set_config(db, "voice.stt_api_key", None)
        await crud.set_config(db, "voice.stt_model", stt_model)
        await crud.log_admin_action(
            db, user_id=user_id, action="voice_config.save_stt_backend",
            entity_type="config", after_value={"stt_url": stt_url, "stt_model": stt_model},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/voice-config?success=stt_backend_updated", status_code=302)

    elif action == "save_voice_quota":
        try:
            tts_qt = int(form.get("tts_quota_tokens", "100"))
            tts_qt = max(0, min(100000, tts_qt))
        except (ValueError, TypeError):
            tts_qt = 100
        try:
            stt_qt = int(form.get("stt_quota_tokens", "200"))
            stt_qt = max(0, min(100000, stt_qt))
        except (ValueError, TypeError):
            stt_qt = 200
        await crud.set_config(db, "voice_api.tts_quota_tokens", tts_qt)
        await crud.set_config(db, "voice_api.stt_quota_tokens", stt_qt)
        await crud.log_admin_action(
            db, user_id=user_id, action="voice_config.save_quota",
            entity_type="config",
            after_value={"tts_quota_tokens": tts_qt, "stt_quota_tokens": stt_qt},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/voice-config?success=quota_updated", status_code=302)

    return RedirectResponse(url="/admin/voice-config?error=Unknown+action", status_code=302)


# ---------------------------------------------------------------------------
# Admin OCR Configuration
# ---------------------------------------------------------------------------


@dashboard_router.get("/admin/ocr-config")
def _ocr_model_choices(all_models, aliases):
    """Names offered as the OCR default: every multimodal model, plus each
    alias whose target is one. Returns (sorted names, {alias: target})."""
    names = {m.name for m in all_models if getattr(m, "supports_multimodal", False)}
    alias_map = {a.alias_name: a.target_model for a in aliases if a.target_model in names}
    return sorted(names | set(alias_map)), alias_map


async def admin_ocr_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin OCR configuration page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Multimodal models for the dropdown, plus aliases that point at one. The
    # saved default is an alias (default-ocr -> dots.MOCR) and rendered as
    # "not currently available" because aliases were never in the list.
    all_models = await crud.get_all_models_with_backends(db)
    aliases = await crud.get_all_model_aliases(db)
    multimodal_models, multimodal_aliases = _ocr_model_choices(all_models, aliases)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/ocr_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "multimodal_models": multimodal_models,
            "multimodal_aliases": multimodal_aliases,
            "enabled": await crud.get_config_json(db, "ocr.enabled", True),
            "default_model": await crud.get_config_json(db, "ocr.default_model", "qwen/qwen3.5-122b"),
            "chunk_size": await crud.get_config_json(db, "ocr.chunk_size", 6),
            "overlap": await crud.get_config_json(db, "ocr.overlap", 2),
            "dpi": await crud.get_config_json(db, "ocr.dpi", 200),
            "max_pages": await crud.get_config_json(db, "ocr.max_pages", 200),
            "max_file_size_mb": await crud.get_config_json(db, "ocr.max_file_size_mb", 100),
            "max_concurrent_chunks": await crud.get_config_json(db, "ocr.max_concurrent_chunks", 4),
            "max_documents_per_user": await crud.get_config_json(db, "ocr.max_documents_per_user", 2),
            "max_documents": await crud.get_config_json(db, "ocr.max_documents", 8),
            "max_concurrent_conversions": await crud.get_config_json(db, "ocr.max_concurrent_conversions", 2),
            "queue_wait_seconds": await crud.get_config_json(db, "ocr.queue_wait_seconds", 60),
            "max_waiting_per_user": await crud.get_config_json(db, "ocr.max_waiting_per_user", 4),
            "max_waiting": await crud.get_config_json(db, "ocr.max_waiting", 16),
            "min_chars_per_page": await crud.get_config_json(db, "ocr.min_chars_per_page", 400),
            "max_retries": await crud.get_config_json(db, "ocr.max_retries", 2),
            "max_tokens": await crud.get_config_json(db, "ocr.max_tokens", 16384),
            "max_tokens_per_page": await crud.get_config_json(db, "ocr.max_tokens_per_page", 4096),
            "temperature": await crud.get_config_json(db, "ocr.temperature", 0.1),
            "prompt_ocrmd": await crud.get_config_json(db, "ocr.prompt_ocrmd", ""),
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/ocr-config")
async def admin_ocr_config_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle OCR config form submission."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()

    await crud.set_config(db, "ocr.enabled", "enabled" in form)
    await crud.set_config(db, "ocr.default_model", form.get("default_model", "").strip() or "qwen/qwen3.5-122b")

    # Integer configs with bounds
    int_configs = {
        "ocr.chunk_size": ("chunk_size", 6, 1, 20),
        "ocr.overlap": ("overlap", 2, 0, 10),
        "ocr.dpi": ("dpi", 200, 72, 600),
        "ocr.max_pages": ("max_pages", 200, 1, 1000),
        "ocr.max_file_size_mb": ("max_file_size_mb", 100, 1, 500),
        "ocr.max_concurrent_chunks": ("max_concurrent_chunks", 4, 1, 32),
        # Load limits (services/ocr_admission.py); 0 = unlimited for documents.
        "ocr.max_documents_per_user": ("max_documents_per_user", 2, 0, 50),
        "ocr.max_documents": ("max_documents", 8, 0, 500),
        "ocr.max_concurrent_conversions": ("max_concurrent_conversions", 2, 1, 32),
        # 0 = refuse at once instead of waiting. The wait-line caps have no
        # "unlimited": waiting requests hold their uploads in memory.
        "ocr.queue_wait_seconds": ("queue_wait_seconds", 60, 0, 600),
        "ocr.max_waiting_per_user": ("max_waiting_per_user", 4, 1, 100),
        "ocr.max_waiting": ("max_waiting", 16, 1, 1000),
        "ocr.min_chars_per_page": ("min_chars_per_page", 400, 0, 2000),
        "ocr.max_retries": ("max_retries", 2, 0, 5),
        "ocr.max_tokens": ("max_tokens", 16384, 1024, 65536),
        "ocr.max_tokens_per_page": ("max_tokens_per_page", 4096, 256, 65536),
    }
    for key, (field, default, lo, hi) in int_configs.items():
        try:
            val = int(form.get(field, str(default)))
            val = max(lo, min(hi, val))
        except (ValueError, TypeError):
            val = default
        await crud.set_config(db, key, val)

    # Float config
    try:
        temp = float(form.get("temperature", "0.1"))
        temp = max(0.0, min(1.0, temp))
    except (ValueError, TypeError):
        temp = 0.1
    await crud.set_config(db, "ocr.temperature", temp)

    # Prompt templates (stored as JSON strings)
    for key, field in [("ocr.prompt_ocrmd", "prompt_ocrmd")]:
        val = form.get(field, "").strip()
        if val:
            await crud.set_config(db, key, val)

    _ip = get_client_ip(request)
    await crud.log_admin_action(
        db, user_id=user_id, action="ocr_config.save",
        entity_type="config",
        after_value={"model": form.get("default_model"), "enabled": "enabled" in form},
        ip_address=_ip,
    )
    await db.commit()
    return RedirectResponse(url="/admin/ocr-config?success=config_updated", status_code=302)


# ---------------------------------------------------------------------------
# Admin Image Generation Config
# ---------------------------------------------------------------------------

@dashboard_router.get("/admin/images-config")
async def admin_images_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    search: Optional[str] = None,
    override: Optional[str] = None,
    page: int = 1,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin image generation configuration page."""
    from sqlalchemy import select, func
    from backend.app.db.models import Modality, User as UserModel
    from backend.app.services import image_matting as _image_matting
    from backend.app.services import image_watermark as _image_watermark

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Model names for dropdowns. An admin modality override (migration 100)
    # wins over the discovery heuristic, same as routing does.
    all_models = await crud.get_all_models_with_backends(db)

    def _eff_modality(m):
        return m.modality_override if m.modality_override is not None else m.modality

    diffusion_models = sorted({
        m.name for m in all_models
        if _eff_modality(m) == Modality.IMAGE_GENERATION
    })
    chat_models = sorted({
        m.name for m in all_models
        if _eff_modality(m) in (Modality.CHAT, Modality.MULTIMODAL)
    })

    # Image access is a global default plus per-user exceptions. The list below
    # is ONLY the exceptions, and which exception it is depends on the global:
    # with the default ON the interesting users are the denied, with it OFF the
    # allowed. A redundant override (equal to the global) resolves to the same
    # answer as inheriting, so it is excluded by the query rather than hidden in
    # the template.
    from backend.app.services import feature_access

    default_enabled = await feature_access.image_default_enabled(db)
    exception_kind = feature_access.exception_kind(default_enabled)

    # By default the list shows the EXCEPTIONS. But an override in the same
    # direction as the global is still a real row that outranks a future flip
    # of the default — migration 075 deliberately preserves 49 of them — so the
    # counter badges are filters, and every override is reachable from the UI
    # in whichever direction it points.
    list_kind = override if override in ("on", "off", "set") else exception_kind
    filtered = list_kind != exception_kind

    # The list is searchable: with a large exception population, restoring one
    # named person's access must not mean paging 50 at a time looking for them.
    per_page = 50
    exceptions_list, exception_total = await crud.get_users(
        db, skip=(page - 1) * per_page, limit=per_page,
        is_active=True, sort_by="username", sort_dir="asc",
        image_override=list_kind, search=search,
    )
    total_pages = max(1, (exception_total + per_page - 1) // per_page)

    # Search also matches users who are NOT currently exceptions, so an admin
    # can add one. Capped, with the true total reported so a truncated result
    # never reads as "no such person".
    search_results = []
    search_total = 0
    search_limit = 20
    if search:
        search_results, search_total = await crud.get_users(
            db, skip=0, limit=search_limit, search=search, is_active=True,
            sort_by="username", sort_dir="asc",
        )

    _active = [UserModel.deleted_at.is_(None), UserModel.is_active == True]  # noqa: E712

    async def _count(*extra):
        result = await db.execute(
            select(func.count()).select_from(UserModel).where(*_active, *extra)
        )
        return result.scalar() or 0

    active_total = await _count()
    effective_count = await _count(
        feature_access.access_filter(UserModel.image_generation_enabled, default_enabled)
    )
    forced_on_count = await _count(UserModel.image_generation_enabled.is_(True))
    forced_off_count = await _count(UserModel.image_generation_enabled.is_(False))

    # Effective state is resolved server-side, with the same function the gates
    # use, so the template cannot drift from the enforcement decision.
    def _row(u):
        return {
            "user": u,
            "override": u.image_generation_enabled,
            "effective": feature_access.resolve_feature_access(
                u.image_generation_enabled, default_enabled
            ),
        }

    exception_rows = [_row(u) for u in exceptions_list]
    search_rows = [_row(u) for u in search_results]

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/images_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "diffusion_models": diffusion_models,
            "chat_models": chat_models,
            "enabled": await crud.get_config_json(db, "img.enabled", True),
            "default_model": await crud.get_config_json(db, "img.default_model", "black-forest-labs/FLUX.2-dev"),
            "default_size": await crud.get_config_json(db, "img.default_size", "1024x1024"),
            "max_n": await crud.get_config_json(db, "img.max_n", 4),
            "default_steps": await crud.get_config_json(db, "img.default_steps", 20),
            "max_steps": await crud.get_config_json(db, "img.max_steps", 50),
            "default_guidance_scale": await crud.get_config_json(db, "img.default_guidance_scale", 3.5),
            "allowed_sizes": await crud.get_config_json(db, "img.allowed_sizes", "512x512,768x768,1024x1024,1024x768,768x1024"),
            "max_width": await crud.get_config_json(db, "img.max_width", 1024),
            "max_height": await crud.get_config_json(db, "img.max_height", 1024),
            "policy": await crud.get_config_json(db, "img.policy", ""),
            "quota_tokens_per_image": await crud.get_config_json(
                db, "img.quota_tokens_per_image", InferenceService.DEFAULT_IMAGE_TOKEN_COST
            ),
            "watermark_enabled": await crud.get_config_json(db, "img.watermark_enabled", True),
            "watermark_text": await crud.get_config_json(
                db, "img.watermark_text", _image_watermark.WATERMARK_DEFAULT_TEXT
            ),
            "watermark_max_chars": _image_watermark.WATERMARK_MAX_CHARS,
            "transparent_enabled": await crud.get_config_json(db, "img.transparent_enabled", False),
            "matting_url": await crud.get_config_json(db, "img.matting_url", ""),
            # Only whether a key is stored; the key itself never reaches the page.
            "matting_key_set": bool(await crud.get_config_json(db, "img.matting_api_key", "")),
            "matting_timeout": int(_image_matting.clean_timeout(
                await crud.get_config_json(db, "img.matting_timeout", _image_matting.DEFAULT_TIMEOUT)
            )),
            "matting_max_timeout": int(_image_matting.MAX_TIMEOUT),
            "judge_model": await crud.get_config_json(db, "img.judge_model", ""),
            "judge_model_secondary": await crud.get_config_json(db, "img.judge_model_secondary", ""),
            "enabled_by_default": default_enabled,
            "exception_rows": exception_rows,
            "exception_total": exception_total,
            "exception_kind": exception_kind,
            "list_kind": list_kind,
            "filtered": filtered,
            "search_rows": search_rows,
            "search_total": search_total,
            "search_limit": search_limit,
            "total_pages": total_pages,
            "page": page,
            "search": search,
            "active_total": active_total,
            "effective_count": effective_count,
            "forced_on_count": forced_on_count,
            "forced_off_count": forced_off_count,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/images-config")
async def admin_images_config_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle image config form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action", "")
    _ip = get_client_ip(request)

    if action == "save_config":
        # Watermark payload is validated BEFORE anything is written so a bad
        # value can't land half a save. TrustMark carries 61 bits = 8 ASCII
        # chars; the service enforces the same rule at encode time. A cleared
        # text field with the toggle OFF is fine — the toggle saves and the
        # stored payload is left untouched, so re-enabling later still has a
        # valid value.
        from urllib.parse import quote_plus as _qp
        from backend.app.services.image_watermark import validate_watermark_text

        # Flat quota cost per generated image. Validated BEFORE any write so a
        # bad value can't land half a save, same as the watermark text below.
        # 0 means images are free; the ceiling is a sanity bound, not policy.
        raw_cost = (form.get("quota_tokens_per_image") or "").strip()
        try:
            quota_per_image = int(raw_cost) if raw_cost else InferenceService.DEFAULT_IMAGE_TOKEN_COST
        except (TypeError, ValueError):
            return RedirectResponse(
                url="/admin/images-config?error=Tokens+per+image+must+be+a+whole+number",
                status_code=302,
            )
        if not (0 <= quota_per_image <= 10_000_000):
            return RedirectResponse(
                url="/admin/images-config?error=Tokens+per+image+must+be+0+(free)+to+10000000",
                status_code=302,
            )

        # Transparent backgrounds (the matting server). Validated BEFORE any
        # write, like the fields above. Turning the feature on needs a URL;
        # a blank key field keeps the stored key. A form that does not carry
        # this card at all (a tab opened before the card existed) leaves
        # these settings alone instead of reading "absent" as "off".
        from backend.app.services import image_matting as _image_matting

        matting_posted = "matting_settings" in form
        transparent_on = "transparent_enabled" in form
        matting_url = (form.get("matting_url") or "").strip().rstrip("/")
        matting_error = None
        if not matting_posted:
            pass
        elif matting_url:
            matting_error = _image_matting.validate_server_url(matting_url)
        elif transparent_on:
            matting_error = "Transparent backgrounds need a matting server URL."
        raw_timeout = (form.get("matting_timeout") or "").strip()
        try:
            matting_timeout = int(raw_timeout) if raw_timeout else int(_image_matting.DEFAULT_TIMEOUT)
        except (TypeError, ValueError):
            matting_timeout = 0
        if matting_posted and not matting_error and not 1 <= matting_timeout <= int(_image_matting.MAX_TIMEOUT):
            matting_error = (
                f"Matting timeout must be 1 to {int(_image_matting.MAX_TIMEOUT)} seconds."
            )
        matting_key = (form.get("matting_api_key") or "").strip()
        if matting_posted and not matting_error and matting_key and "matting_api_key_clear" not in form:
            matting_error = _image_matting.validate_api_key(matting_key)
        if matting_error:
            return RedirectResponse(
                url=f"/admin/images-config?error={_qp(matting_error)}", status_code=302
            )

        wm_on = "watermark_enabled" in form
        wm_text = (form.get("watermark_text") or "").strip()
        if wm_on or wm_text:
            wm_error = validate_watermark_text(wm_text)
            if wm_error:
                return RedirectResponse(
                    url=f"/admin/images-config?error={_qp(wm_error)}", status_code=302
                )
            await crud.set_config(db, "img.watermark_text", wm_text)
        if matting_posted:
            await crud.set_config(db, "img.transparent_enabled", transparent_on)
            await crud.set_config(db, "img.matting_url", matting_url)
            await crud.set_config(db, "img.matting_timeout", matting_timeout)
            if "matting_api_key_clear" in form:
                await crud.set_config(db, "img.matting_api_key", "")
            elif matting_key:
                await crud.set_config(db, "img.matting_api_key", matting_key)
        await crud.set_config(db, "img.quota_tokens_per_image", quota_per_image)
        await crud.set_config(db, "img.watermark_enabled", wm_on)

        await crud.set_config(db, "img.enabled", "enabled" in form)
        # The per-user DEFAULT, distinct from the kill switch above. Flipping it
        # must NOT rewrite users.image_generation_enabled — see the comment on
        # the redirect below.
        await crud.set_config(
            db, "img.enabled_by_default", "enabled_by_default" in form
        )
        await crud.set_config(db, "img.default_model", form.get("default_model", "").strip() or "black-forest-labs/FLUX.2-dev")
        await crud.set_config(db, "img.default_size", form.get("default_size", "").strip() or "1024x1024")
        await crud.set_config(db, "img.allowed_sizes", form.get("allowed_sizes", "").strip())
        await crud.set_config(db, "img.policy", form.get("policy", "").strip())
        await crud.set_config(db, "img.judge_model", form.get("judge_model", "").strip())
        await crud.set_config(db, "img.judge_model_secondary", form.get("judge_model_secondary", "").strip())

        int_configs = {
            "img.max_n": ("max_n", 4, 1, 10),
            "img.default_steps": ("default_steps", 20, 1, 100),
            "img.max_steps": ("max_steps", 50, 1, 200),
            "img.max_width": ("max_width", 1024, 256, 4096),
            "img.max_height": ("max_height", 1024, 256, 4096),
        }
        for key, (field, default, lo, hi) in int_configs.items():
            try:
                val = int(form.get(field, str(default)))
                val = max(lo, min(hi, val))
            except (ValueError, TypeError):
                val = default
            await crud.set_config(db, key, val)

        # Float config
        try:
            guidance = float(form.get("default_guidance_scale", "3.5"))
            guidance = max(0.0, min(20.0, guidance))
        except (ValueError, TypeError):
            guidance = 3.5
        await crud.set_config(db, "img.default_guidance_scale", guidance)

        await crud.log_admin_action(
            db, user_id=user_id, action="images_config.save",
            entity_type="config",
            after_value={
                "enabled": "enabled" in form,
                "enabled_by_default": "enabled_by_default" in form,
                "model": form.get("default_model"),
                **({"transparent_backgrounds": transparent_on, "matting_url": matting_url}
                   if matting_posted else {}),
            },
            ip_address=_ip,
        )
        await db.commit()
        # Propagate to this worker's nav cache immediately; the background
        # refresh loop converges the others within its interval.
        from backend.app.services import feature_access

        await feature_access.refresh_feature_access_cache(db)
        return RedirectResponse(url="/admin/images-config?success=config_updated", status_code=302)

    elif action == "set_user_override":
        # Explicit three-way set, NOT a negation of the current value. The old
        # `not target_user.image_generation_enabled` is actively wrong on a
        # tri-state column: `not None` is True, so touching an inheriting user
        # silently wrote a force-ON that would survive the global being turned
        # off. This is the only failure in the feature that fails OPEN.
        try:
            target_id = int(form.get("user_id", 0))
        except (TypeError, ValueError):
            return RedirectResponse(url="/admin/images-config?error=Invalid+user", status_code=302)

        value_raw = (form.get("value") or "").strip()
        if value_raw not in ("allow", "deny", "inherit"):
            return RedirectResponse(url="/admin/images-config?error=Invalid+value", status_code=302)
        new_val = {"allow": True, "deny": False, "inherit": None}[value_raw]

        target_user = await crud.get_user_by_id(db, target_id)
        if not target_user:
            return RedirectResponse(url="/admin/images-config?error=User+not+found", status_code=302)

        # Record what was actually there, rather than inferring it from the new
        # value; None must survive into the log as null so "was inheriting" is
        # distinguishable from "was explicitly off".
        before_val = target_user.image_generation_enabled
        target_user.image_generation_enabled = new_val

        await crud.log_admin_action(
            db, user_id=user_id, action="images_config.set_user_override",
            entity_type="user", entity_id=str(target_id),
            before_value={"image_generation_enabled": before_val},
            after_value={"image_generation_enabled": new_val},
            ip_address=_ip,
        )
        await db.commit()
        status_msg = {
            "allow": "user_allowed", "deny": "user_denied", "inherit": "user_inherit",
        }[value_raw]
        # Carry the admin's search context back so acting on a searched user
        # does not dump them to an unfiltered page 1.
        suffix = ""
        keep_search = (form.get("user_search") or "").strip()
        if keep_search:
            suffix = f"&search={quote_plus(keep_search)}"
        return RedirectResponse(
            url=f"/admin/images-config?success={status_msg}{suffix}", status_code=302
        )

    return RedirectResponse(url="/admin/images-config?error=Unknown+action", status_code=302)


# ---------------------------------------------------------------------------
# Admin Video Generation Config
# ---------------------------------------------------------------------------

@dashboard_router.get("/admin/video-config")
async def admin_video_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    search: Optional[str] = None,
    page: int = 1,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin video generation configuration page."""
    from sqlalchemy import func, select
    from backend.app.db.models import Modality, User as UserModel

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    all_models = await crud.get_all_models_with_backends(db)
    video_models = sorted({
        m.name for m in all_models
        if (m.modality_override if m.modality_override is not None else m.modality) == Modality.VIDEO_GENERATION
    })

    per_page = 50
    users_list, total_count = await crud.get_users(
        db, skip=(page - 1) * per_page, limit=per_page,
        search=search, is_active=True, sort_by="username", sort_dir="asc",
    )
    total_pages = max(1, (total_count + per_page - 1) // per_page)

    enabled_result = await db.execute(
        select(func.count()).select_from(UserModel).where(
            UserModel.video_generation_enabled == True,  # noqa: E712
            UserModel.deleted_at.is_(None),
            UserModel.is_active == True,  # noqa: E712
        )
    )
    enabled_count = enabled_result.scalar() or 0

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/video_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "video_models": video_models,
            "users": users_list,
            "total_pages": total_pages,
            "current_page": page,
            "search": search,
            "enabled_count": enabled_count,
            "total_count": total_count,
            "success": success,
            "error": error,
            "enabled": await crud.get_config_json(db, "vid.enabled", False),
            "default_model": await crud.get_config_json(db, "vid.default_model", "lightricks/ltx-2.3-distilled"),
            "default_size": await crud.get_config_json(db, "vid.default_size", "1280x704"),
            "allowed_sizes": await crud.get_config_json(db, "vid.allowed_sizes", "1280x704,704x1280,1024x576,768x448"),
            "allowed_durations": await crud.get_config_json(db, "vid.allowed_durations", "4,5,8,10,12,15,20"),
            "default_quality": await crud.get_config_json(db, "vid.default_quality", "standard"),
            "max_concurrent_jobs_per_user": await crud.get_config_json(db, "vid.max_concurrent_jobs_per_user", 1),
            "max_total_seconds": await crud.get_config_json(db, "vid.max_total_seconds", 30),
            "token_cost_per_second": await crud.get_config_json(db, "vid.token_cost_per_second", 2000),
            "user_storage_cap_gb": await crud.get_config_json(db, "vid.user_storage_cap_gb", 50),
        },
    )


@dashboard_router.post("/admin/video-config")
async def admin_video_config_post(request: Request, db: AsyncSession = Depends(get_async_db)):
    """Handle video config form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action", "")
    _ip = get_client_ip(request)

    if action == "save_config":
        await crud.set_config(db, "vid.enabled", "enabled" in form)
        await crud.set_config(db, "vid.default_model", form.get("default_model", "").strip() or "lightricks/ltx-2.3-distilled")
        await crud.set_config(db, "vid.default_size", form.get("default_size", "").strip() or "1280x704")
        await crud.set_config(db, "vid.allowed_sizes", form.get("allowed_sizes", "").strip())
        await crud.set_config(db, "vid.allowed_durations", form.get("allowed_durations", "").strip())
        await crud.set_config(db, "vid.default_quality", form.get("default_quality", "").strip() or "standard")

        int_configs = {
            "vid.max_concurrent_jobs_per_user": ("max_concurrent_jobs_per_user", 1, 1, 10),
            "vid.max_total_seconds": ("max_total_seconds", 30, 1, 600),
            "vid.token_cost_per_second": ("token_cost_per_second", 2000, 0, 1_000_000),
            "vid.user_storage_cap_gb": ("user_storage_cap_gb", 50, 0, 10_000),
        }
        for key, (field, default, lo, hi) in int_configs.items():
            try:
                val = max(lo, min(hi, int(form.get(field, str(default)))))
            except (ValueError, TypeError):
                val = default
            await crud.set_config(db, key, val)

        await crud.log_admin_action(
            db, user_id=user_id, action="video_config.save", entity_type="config",
            after_value={"enabled": "enabled" in form, "model": form.get("default_model")},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/video-config?success=config_updated", status_code=302)

    elif action == "toggle_user":
        target_id = int(form.get("user_id", 0))
        target_user = await crud.get_user_by_id(db, target_id)
        if not target_user:
            return RedirectResponse(url="/admin/video-config?error=User+not+found", status_code=302)
        new_val = not target_user.video_generation_enabled
        target_user.video_generation_enabled = new_val
        await crud.log_admin_action(
            db, user_id=user_id, action="video_config.toggle_user",
            entity_type="user", entity_id=str(target_id),
            before_value={"video_generation_enabled": not new_val},
            after_value={"video_generation_enabled": new_val},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(
            url=f"/admin/video-config?success={'user_enabled' if new_val else 'user_disabled'}",
            status_code=302,
        )

    return RedirectResponse(url="/admin/video-config?error=Unknown+action", status_code=302)


# ---------------------------------------------------------------------------
# Admin 3D (image-to-mesh) configuration
# ---------------------------------------------------------------------------

_MESH_INT_CONFIGS = {
    # key: (form field, default, min, max)
    "mesh.max_concurrent_jobs_per_user": ("max_concurrent_jobs_per_user", 2, 1, 10),
    "mesh.token_cost_textured": ("token_cost_textured", 10000, 0, 10_000_000),
    "mesh.token_cost_untextured": ("token_cost_untextured", 5000, 0, 10_000_000),
    "mesh.user_storage_cap_gb": ("user_storage_cap_gb", 20, 0, 10_000),
    "mesh.max_image_upload_mb": ("max_image_upload_mb", 10, 1, 64),
    "mesh.default_texture_size": ("default_texture_size", 2048, 256, 8192),
    "mesh.default_target_faces": ("default_target_faces", 40000, 1000, 5_000_000),
    "mesh.min_target_faces": ("min_target_faces", 5000, 100, 5_000_000),
    "mesh.max_target_faces": ("max_target_faces", 300000, 1000, 10_000_000),
}


async def _mesh_json_config(db: AsyncSession, key: str) -> dict:
    raw = await crud.get_config_json(db, key, {})
    return raw if isinstance(raw, dict) else {}


@dashboard_router.get("/admin/mesh-config")
async def admin_mesh_config_old_path():
    """The page's pre-release path."""
    return RedirectResponse(url="/admin/meshes", status_code=301)


@dashboard_router.get("/admin/meshes")
async def admin_mesh_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    search: Optional[str] = None,
    page: int = 1,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin -> Meshes: the image-to-mesh service (/v1/meshes and the 3D tab),
    its models' settings, licenses, and per-user access."""
    from sqlalchemy import func, select
    from backend.app.db.models import Modality, User as UserModel
    from backend.app.services import mesh_models as mm

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    all_models = await crud.get_all_models_with_backends(db)
    mesh_models = sorted({
        m.name for m in all_models
        if (m.modality_override if m.modality_override is not None else m.modality) == Modality.MESH_GENERATION
    })
    aliases = {a.alias_name: a.target_model for a in await crud.get_all_model_aliases(db)}
    default_model = await crud.get_config_json(db, "mesh.default_model", "default-mesh")
    settings = await _mesh_json_config(db, "mesh.model_settings")
    acceptance = await _mesh_json_config(db, "mesh.license_acceptance")

    model_rows = []
    for name in mesh_models:
        family = mm.family_for_model(name)
        own = settings.get(name) if isinstance(settings.get(name), dict) else {}
        defaults = mm.FAMILY_OPTION_DEFAULTS.get(family, {})
        model_rows.append({
            "name": name,
            "family": family,
            "label": mm.FAMILY_LABELS.get(family, "Unknown model family (no tunable settings)"),
            "license": mm.LICENSES.get(family),
            "license_ok": not (mm.LICENSES.get(family) or {}).get("requires_acceptance") or family in acceptance,
            "max_faces": own.get("max_faces") or "",
            "max_texture_size": own.get("max_texture_size") or "",
            "recommended": mm.RECOMMENDED_CAPS.get(family, {}),
            "options": [
                {"name": opt, **spec, "default": defaults.get(opt), "value": (own.get("options") or {}).get(opt, "")}
                for opt, spec in mm.FAMILY_OPTIONS.get(family, {}).items()
            ],
        })
    # Licenses for every known family, registered or not (so terms can be
    # accepted before the model goes live).
    licenses = [
        {"family": fam, "label": mm.FAMILY_LABELS[fam], **lic, "acceptance": acceptance.get(fam),
         "registered": any(r["family"] == fam for r in model_rows)}
        for fam, lic in mm.LICENSES.items()
    ]

    per_page = 50
    users_list, total_count = await crud.get_users(
        db, skip=(page - 1) * per_page, limit=per_page,
        search=search, is_active=True, sort_by="username", sort_dir="asc",
    )
    total_pages = max(1, (total_count + per_page - 1) // per_page)
    enabled_count = (await db.execute(
        select(func.count()).select_from(UserModel).where(
            UserModel.mesh_generation_enabled == True,  # noqa: E712
            UserModel.deleted_at.is_(None),
            UserModel.is_active == True,  # noqa: E712
        )
    )).scalar() or 0

    values = {
        field: await crud.get_config_json(db, key, default)
        for key, (field, default, _lo, _hi) in _MESH_INT_CONFIGS.items()
    }
    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/mesh_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "mesh_models": mesh_models,
            "users": users_list,
            "total_pages": total_pages,
            "current_page": page,
            "search": search,
            "enabled_count": enabled_count,
            "total_count": total_count,
            "success": success,
            "error": error,
            "active": "meshes",
            "enabled": await crud.get_config_json(db, "mesh.enabled", False),
            "default_model": default_model,
            "default_model_resolved": aliases.get(default_model, default_model),
            "mesh_aliases": {a: t for a, t in aliases.items() if t in mesh_models or a.startswith("default-mesh")},
            "model_rows": model_rows,
            "licenses": licenses,
            "allowed_texture_sizes": await crud.get_config_json(db, "mesh.allowed_texture_sizes", "1024,2048,4096"),
            "background_removal": await crud.get_config_json(db, "mesh.background_removal", True),
            **values,
        },
    )


@dashboard_router.post("/admin/meshes")
async def admin_mesh_config_post(request: Request, db: AsyncSession = Depends(get_async_db)):
    """Handle Admin -> Meshes form submissions."""
    from urllib.parse import quote_plus

    from backend.app.services import mesh_models as mm

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action", "")
    _ip = get_client_ip(request)

    if action == "save_config":
        # Validate the whole form first (nothing is saved on an error): the
        # texture sizes and face range must be ones every mesh worker accepts,
        # and min <= default <= max, default size among the allowed sizes.
        sizes: list = []
        for part in str(form.get("allowed_texture_sizes", "")).split(","):
            try:
                size = int(part)
            except ValueError:
                continue
            if size in mm.WORKER_TEXTURE_SIZES and size not in sizes:
                sizes.append(size)
        sizes = sorted(sizes) or list(mm.WORKER_TEXTURE_SIZES)
        new: dict = {
            "mesh.enabled": "enabled" in form,
            "mesh.background_removal": "background_removal" in form,
            "mesh.default_model": form.get("default_model", "").strip() or "default-mesh",
            "mesh.allowed_texture_sizes": ",".join(str(s) for s in sizes),
        }
        for key, (field, default, lo, hi) in _MESH_INT_CONFIGS.items():
            try:
                new[key] = max(lo, min(hi, int(form.get(field, str(default)))))
            except (ValueError, TypeError):
                new[key] = default
        w_lo, w_hi = mm.WORKER_FACE_RANGE
        problems = []
        if not w_lo <= new["mesh.min_target_faces"] <= new["mesh.max_target_faces"] <= w_hi:
            problems.append(f"faces must satisfy {w_lo:,} <= min <= max <= {w_hi:,}")
        if not new["mesh.min_target_faces"] <= new["mesh.default_target_faces"] <= new["mesh.max_target_faces"]:
            problems.append("the default target faces must be between the min and the max")
        if new["mesh.default_texture_size"] not in sizes:
            problems.append(f"the default texture size must be one of the allowed sizes ({', '.join(map(str, sizes))})")
        if problems:
            return RedirectResponse(url="/admin/meshes?error=" + quote_plus("Not saved: " + "; ".join(problems)), status_code=302)
        before = {key: await crud.get_config_json(db, key, None) for key in new}
        for key, val in new.items():
            await crud.set_config(db, key, val)
        await crud.log_admin_action(
            db, user_id=user_id, action="mesh_config.save", entity_type="config",
            before_value=before, after_value=new, ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/meshes?success=config_updated", status_code=302)

    if action == "toggle_user":
        try:
            target_id = int(form.get("user_id", 0))
        except (TypeError, ValueError):
            target_id = 0
        target_user = await crud.get_user_by_id(db, target_id)
        if not target_user:
            return RedirectResponse(url="/admin/meshes?error=User+not+found", status_code=302)
        new_val = not target_user.mesh_generation_enabled
        target_user.mesh_generation_enabled = new_val
        await crud.log_admin_action(
            db, user_id=user_id, action="mesh_config.toggle_user",
            entity_type="user", entity_id=str(target_id),
            before_value={"mesh_generation_enabled": not new_val},
            after_value={"mesh_generation_enabled": new_val},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(
            url=f"/admin/meshes?success={'user_enabled' if new_val else 'user_disabled'}",
            status_code=302,
        )

    if action == "save_model":
        # One model's caps and settings, stored in mesh.model_settings.
        model = str(form.get("model", "")).strip()
        if not model:
            return RedirectResponse(url="/admin/meshes?error=No+model+given", status_code=302)
        family = mm.family_for_model(model)
        entry: dict = {}
        # A model's caps must sit inside the service-wide range (a cap below the
        # service minimum, or a texture cap below every allowed size, could not
        # be honoured).
        from backend.app.api.mesh_api import _limits as _mesh_limits

        svc = await _mesh_limits(db)          # sanitized service-wide limits
        svc_min, svc_max, svc_sizes = svc["min_faces"], svc["max_faces"], svc["texture_sizes"]
        try:
            raw = str(form.get("max_faces", "")).strip()
            if raw:
                value = int(raw)
                if not svc_min <= value <= svc_max:
                    raise ValueError(f"'max_faces' must be within the service range, {svc_min:,} to {svc_max:,}")
                entry["max_faces"] = value
            raw = str(form.get("max_texture_size", "")).strip()
            if raw:
                value = int(raw)
                if value not in svc_sizes:
                    raise ValueError(f"'max_texture_size' must be one of the allowed sizes ({', '.join(map(str, svc_sizes))})")
                entry["max_texture_size"] = value
            options = mm.clean_options(family, {
                name: form.get(f"opt_{name}") for name in mm.FAMILY_OPTIONS.get(family, {})
            })
        except ValueError as exc:
            msg = str(exc) if "must be" in str(exc) else "Invalid number"
            return RedirectResponse(url=f"/admin/meshes?error={quote_plus(model + ': ' + msg)}", status_code=302)
        if options:
            entry["options"] = options
        settings = await _mesh_json_config(db, "mesh.model_settings")
        before = settings.get(model)
        if entry:
            settings[model] = entry
        else:
            settings.pop(model, None)
        await crud.set_config(db, "mesh.model_settings", settings)
        await crud.log_admin_action(
            db, user_id=user_id, action="mesh_config.save_model", entity_type="config",
            entity_id=model, before_value=before, after_value=entry or None, ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/meshes?success=model_saved", status_code=302)

    if action in ("accept_license", "revoke_license"):
        family = str(form.get("family", ""))
        lic = mm.LICENSES.get(family)
        if not lic or not lic.get("requires_acceptance"):
            return RedirectResponse(url="/admin/meshes?error=Unknown+license", status_code=302)
        acceptance = await _mesh_json_config(db, "mesh.license_acceptance")
        before = acceptance.get(family)
        if action == "accept_license":
            if form.get("confirm") != "yes":
                return RedirectResponse(
                    url="/admin/meshes?error=Tick+the+box+confirming+you+have+read+the+license+first",
                    status_code=302,
                )
            acceptance[family] = {
                "accepted_by": user.username,
                "accepted_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "license": lic["name"],
            }
        else:
            acceptance.pop(family, None)
        await crud.set_config(db, "mesh.license_acceptance", acceptance)
        await crud.log_admin_action(
            db, user_id=user_id, action=f"mesh_config.{action}", entity_type="config",
            entity_id=family, before_value=before, after_value=acceptance.get(family), ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url=f"/admin/meshes?success={action}", status_code=302)

    return RedirectResponse(url="/admin/meshes?error=Unknown+action", status_code=302)


# ---------------------------------------------------------------------------
# Admin Site Settings (timezone, etc.)
# ---------------------------------------------------------------------------

# Common timezone choices grouped by region
_TIMEZONE_CHOICES = [
    ("US", [
        "America/New_York",
        "America/Chicago",
        "America/Denver",
        "America/Los_Angeles",
        "America/Anchorage",
        "Pacific/Honolulu",
    ]),
    ("Americas", [
        "America/Toronto",
        "America/Vancouver",
        "America/Mexico_City",
        "America/Sao_Paulo",
        "America/Argentina/Buenos_Aires",
    ]),
    ("Europe", [
        "Europe/London",
        "Europe/Paris",
        "Europe/Berlin",
        "Europe/Moscow",
    ]),
    ("Asia / Pacific", [
        "Asia/Tokyo",
        "Asia/Shanghai",
        "Asia/Kolkata",
        "Asia/Singapore",
        "Australia/Sydney",
        "Pacific/Auckland",
    ]),
    ("Other", [
        "UTC",
    ]),
]


@dashboard_router.get("/admin/settings", response_class=HTMLResponse)
async def admin_settings(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin site settings page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    site_url = await crud.get_config_json(db, "app.base_url", get_settings().app_base_url)
    current_tz = await crud.get_config_json(db, "app.timezone", "America/Los_Angeles")
    enforce_num_ctx = await crud.get_config_json(db, "ollama.enforce_num_ctx", True)
    from backend.app.core.reasoning import (
        FALLBACK_DEFAULT_EFFORT, FORWARD_HISTORY_DEFAULT, FORWARD_HISTORY_KEY, GATEWAY_LEVELS,
    )
    default_effort = await crud.get_config_json(db, "reasoning.default_effort", FALLBACK_DEFAULT_EFFORT)
    forward_history = bool(await crud.get_config_json(db, FORWARD_HISTORY_KEY, FORWARD_HISTORY_DEFAULT))
    from backend.app.core.scheduler import affinity as _affinity
    affinity_cfg = _affinity.parse_config(await crud.get_config_json(db, _affinity.CONFIG_KEY, None))
    from backend.app.core.sampling_policy import CONFIG_KEY as _SAMPLING_KEY
    _sampling_raw = await crud.get_config_json(db, _SAMPLING_KEY, {}) or {}
    sampling_policies_json = json.dumps(_sampling_raw, indent=2) if _sampling_raw else ""
    from backend.app.services.decisions import get_decisions_config
    decisions_cfg = await get_decisions_config(db)
    from backend.app.services.decisions.upstream import mask_keys as _mask_upstream_keys
    # Keys are never rendered back into the page; the form shows a placeholder.
    _dec_up_raw = _mask_upstream_keys(await crud.get_config_json(db, "decisions.upstreams", {}) or {})
    decisions_upstreams_json = json.dumps(_dec_up_raw, indent=2) if _dec_up_raw else ""
    from backend.app.services.extract import get_extract_config
    extract_cfg = await get_extract_config(db)
    _ext_up_raw = _mask_upstream_keys(await crud.get_config_json(db, "extract.upstreams", {}) or {})
    extract_upstreams_json = json.dumps(_ext_up_raw, indent=2) if _ext_up_raw else ""

    # Model auto-enrichment config
    auto_enrich = await crud.get_config_json(db, "catalog.auto_enrich", False)
    enrich_model = await crud.get_config_json(db, "catalog.enrich_model", "")
    enrich_api_key = await crud.get_config_json(db, "catalog.enrich_api_key", "")
    brave_api_key = await crud.get_config_json(db, "catalog.brave_api_key", "")

    # Available model names for the enrichment model dropdown
    from sqlalchemy import select, distinct
    from backend.app.db.models import Model
    result = await db.execute(select(distinct(Model.name)).order_by(Model.name))
    available_model_names = [row[0] for row in result.all()]

    # Show current time in configured timezone as preview
    now_in_tz = localtime_filter(datetime.now(timezone.utc), "%Y-%m-%d %H:%M:%S %Z")

    # Use agreement
    agreement = await crud.get_agreement(db)

    # Email / SMTP config
    from backend.app.services.email_service import get_smtp_config
    smtp_config = await get_smtp_config(db)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/settings.html",
        {
            "request": request,
            "user": user,
            **masq,
            "site_url": site_url,
            "current_timezone": current_tz,
            "timezone_choices": _TIMEZONE_CHOICES,
            "now_in_tz": now_in_tz,
            "enforce_num_ctx": enforce_num_ctx,
            "default_effort": default_effort,
            "forward_history": forward_history,
            "affinity": affinity_cfg,
            "affinity_bounds": {
                "min_tokens_floor": _affinity.MIN_PROMPT_TOKENS_FLOOR,
                "min_tokens_ceiling": _affinity.MIN_PROMPT_TOKENS_CEILING,
                "max_skew_ceiling": _affinity.MAX_SKEW_CEILING,
            },
            "reasoning_levels": [lvl for lvl in GATEWAY_LEVELS if lvl != "none"],
            "sampling_policies_json": sampling_policies_json,
            "decisions_enabled": decisions_cfg["enabled"],
            "decisions_default_model": decisions_cfg["default_model"],
            "decisions_auto_model": decisions_cfg.get("auto_model") or "",
            "decisions_allowed_models": ", ".join(decisions_cfg["allowed_models"]),
            "decisions_upstreams_json": decisions_upstreams_json,
            "decisions_upstream_names": sorted(decisions_cfg["upstreams"]),
            "decisions_permutations_json": json.dumps(decisions_cfg["permutations"]),
            "decisions_temperature_json": json.dumps(decisions_cfg["temperature"]),
            "decisions_fallbacks_json": json.dumps(decisions_cfg["fallbacks"]) if decisions_cfg["fallbacks"] else "",
            "extract_enabled": extract_cfg["enabled"],
            "extract_default_model": extract_cfg["default_model"],
            "extract_upstreams_json": extract_upstreams_json,
            "extract_upstream_names": sorted(extract_cfg["upstreams"]),
            "extract_fallbacks_json": json.dumps(extract_cfg["fallbacks"]) if extract_cfg["fallbacks"] else "",
            "extract_max_state_chars": extract_cfg["max_state_chars"],
            "extract_max_fields": extract_cfg["max_fields"],
            "extract_backend_concurrency": extract_cfg["backend_concurrency"],
            "extract_diagnostics": extract_cfg["diagnostics"],
            "auto_enrich": auto_enrich,
            "enrich_model": enrich_model,
            "enrich_api_key": enrich_api_key,
            "brave_api_key": brave_api_key,
            "available_model_names": available_model_names,
            "agreement_text": agreement["text"],
            "agreement_version": agreement["version"],
            "smtp_host": smtp_config["host"],
            "smtp_port": smtp_config["port"],
            "smtp_username": smtp_config["username"],
            "smtp_password": smtp_config["password"],
            "smtp_use_tls": smtp_config["use_tls"],
            "smtp_default_sender": smtp_config["default_sender"],
            "smtp_test_address": smtp_config["test_address"],
            "smtp_blog_sender": smtp_config["blog_sender"],
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/settings")
async def admin_settings_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle site settings form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action")
    _ip = get_client_ip(request)

    if action == "set_site_url":
        url = form.get("site_url", "").strip().rstrip("/")
        if not url:
            return RedirectResponse(url="/admin/settings?error=Site+URL+cannot+be+empty", status_code=302)
        await crud.set_config(
            db, "app.base_url", url, description="Public-facing base URL for this MindRouter installation"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_site_url",
            entity_type="config", detail=f"site_url={url}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=site_url_updated", status_code=302)

    elif action == "set_timezone":
        tz_name = form.get("timezone", "").strip()
        # Validate timezone
        try:
            zoneinfo.ZoneInfo(tz_name)
        except Exception:
            return RedirectResponse(
                url="/admin/settings?error=Invalid+timezone", status_code=302
            )
        await crud.set_config(
            db, "app.timezone", tz_name, description="IANA timezone for displaying dates in the web UI"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_timezone",
            entity_type="config", detail=f"timezone={tz_name}", ip_address=_ip,
        )
        await db.commit()
        _refresh_tz_cache_sync(tz_name)
        return RedirectResponse(url="/admin/settings?success=timezone_updated", status_code=302)

    elif action == "set_enforce_num_ctx":
        val = form.get("enforce_num_ctx") == "on"
        await crud.set_config(
            db, "ollama.enforce_num_ctx", val,
            description="Override user-supplied num_ctx with model config context_length"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_enforce_num_ctx",
            entity_type="config", detail=f"enforce_num_ctx={val}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=enforce_num_ctx_updated", status_code=302)

    elif action == "set_default_effort":
        from backend.app.core.reasoning import InvalidReasoningLevel, normalize_level
        raw = form.get("default_effort", "").strip()
        try:
            # Blank = no gateway default: the model's own default applies
            # (xhigh on Qwen3.8, medium on gpt-oss).
            val = normalize_level(raw) if raw else None
        except InvalidReasoningLevel:
            return RedirectResponse(url="/admin/settings?error=Invalid+reasoning+level", status_code=302)
        if val == "none":
            return RedirectResponse(
                url="/admin/settings?error=The+default+level+applies+when+thinking+is+on%2C+so+it+cannot+be+%27none%27",
                status_code=302,
            )
        await crud.set_config(
            db, "reasoning.default_effort", val,
            description="Reasoning level sent when a client turns thinking on without choosing one (gateway level; blank = model default)"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_default_effort",
            entity_type="config", detail=f"default_effort={val}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=default_effort_updated", status_code=302)

    elif action == "set_forward_history":
        from backend.app.core.reasoning import FORWARD_HISTORY_KEY
        val = form.get("forward_history") == "on"
        await crud.set_config(
            db, FORWARD_HISTORY_KEY, val,
            description="Forward the earlier assistant reasoning clients send back to models without their own override"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_forward_history",
            entity_type="config", detail=f"forward_history={val}", ip_address=_ip,
        )
        await db.commit()
        _reset_reasoning_history_caches()
        return RedirectResponse(url="/admin/settings?success=forward_history_updated", status_code=302)

    elif action == "set_conversation_affinity":
        from backend.app.core.scheduler import affinity as _affinity
        try:
            min_tokens = int(str(form.get("affinity_min_prompt_tokens", "")).strip() or _affinity.DEFAULT_MIN_PROMPT_TOKENS)
            max_skew = int(str(form.get("affinity_max_skew", "")).strip() or _affinity.DEFAULT_MAX_SKEW)
        except ValueError:
            return RedirectResponse(url="/admin/settings?error=" + quote_plus("Conversation affinity: whole numbers only"), status_code=302)
        if not _affinity.MIN_PROMPT_TOKENS_FLOOR <= min_tokens <= _affinity.MIN_PROMPT_TOKENS_CEILING:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus(
                    f"Conversation affinity: minimum prompt size must be {_affinity.MIN_PROMPT_TOKENS_FLOOR:,} to {_affinity.MIN_PROMPT_TOKENS_CEILING:,} tokens"),
                status_code=302,
            )
        if not 0 <= max_skew <= _affinity.MAX_SKEW_CEILING:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus(
                    f"Conversation affinity: extra requests allowed must be 0 to {_affinity.MAX_SKEW_CEILING}"),
                status_code=302,
            )
        val = _affinity.AffinityConfig(
            enabled=form.get("affinity_enabled") == "on", min_prompt_tokens=min_tokens, max_skew=max_skew,
        ).as_dict()
        await crud.set_config(
            db, _affinity.CONFIG_KEY, val,
            description="Send a conversation's next turn to the backend that served its previous turn (prefix cache), unless it is much busier",
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_conversation_affinity", entity_type="config",
            detail=f"enabled={val['enabled']} min_prompt_tokens={min_tokens} max_skew={max_skew}", ip_address=_ip,
        )
        await db.commit()
        _affinity.reset_config_cache()
        return RedirectResponse(url="/admin/settings?success=affinity_updated", status_code=302)

    elif action == "set_sampling_policies":
        from backend.app.core.sampling_policy import CONFIG_KEY as _SAMPLING_KEY
        from backend.app.core.sampling_policy import validate_policies
        raw = form.get("sampling_policies", "")
        policies, errors = validate_policies(raw)
        if errors:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus("Sampling policy: " + "; ".join(errors)[:300]),
                status_code=302,
            )
        value = {
            name: {k: v for k, v in (("min_temperature", pol.min_temperature), ("max_tokens", pol.max_tokens)) if v is not None}
            for name, pol in policies.items()
        }
        await crud.set_config(
            db, _SAMPLING_KEY, value,
            description="Per-model sampling floor (min_temperature) and max_tokens cap applied at the gateway",
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_sampling_policies",
            entity_type="config", detail=f"{len(value)} model(s)", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=sampling_policies_updated", status_code=302)

    elif action == "set_decisions":
        # EXPERIMENTAL System One API (services/decisions). Off by default.
        from backend.app.services.decisions.systemone import parse_permutations, parse_temperature
        from backend.app.services.decisions.upstream import parse_upstreams, restore_keys

        enabled = form.get("decisions_enabled") == "on"
        default_model = form.get("decisions_default_model", "").strip()
        allowed = [m.strip() for m in form.get("decisions_allowed_models", "").split(",") if m.strip()]
        raw_upstreams = form.get("decisions_upstreams", "").strip()
        try:
            upstreams_value = json.loads(raw_upstreams) if raw_upstreams else {}
        except ValueError:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus("Decisions: upstream servers must be valid JSON"),
                status_code=302,
            )
        # The form shows a placeholder instead of each stored key; put the real keys back.
        upstreams_value, key_problems = restore_keys(
            upstreams_value, await crud.get_config_json(db, "decisions.upstreams", {}) or {},
        )
        upstreams, problems = parse_upstreams(upstreams_value)
        problems = key_problems + problems
        if problems:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus("Decisions upstreams: " + "; ".join(problems)[:300]),
                status_code=302,
            )
        # Letter-scoring tuning: option orders averaged and temperature, per question type.
        tuning = {}
        for field_name, parse in (("permutations", parse_permutations), ("temperature", parse_temperature)):
            raw_value = form.get(f"decisions_{field_name}", "").strip()
            try:
                submitted = json.loads(raw_value) if raw_value else {}
            except ValueError:
                return RedirectResponse(
                    url="/admin/settings?error=" + quote_plus(f"Decisions: {field_name} must be valid JSON"),
                    status_code=302,
                )
            value, tuning_problems = parse(submitted)
            if tuning_problems:
                return RedirectResponse(
                    url="/admin/settings?error=" + quote_plus("Decisions " + "; ".join(tuning_problems)[:300]),
                    status_code=302,
                )
            tuning[field_name] = value
        clash = sorted(set(allowed) & set(upstreams))
        if clash:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus(
                    f"Decisions: {', '.join(clash)} cannot be both a vLLM model and an upstream server"),
                status_code=302,
            )
        # What answers instead when a model is not working: model -> model, both offered here.
        raw_fallbacks = form.get("decisions_fallbacks", "").strip()
        try:
            submitted_fallbacks = json.loads(raw_fallbacks) if raw_fallbacks else {}
        except ValueError:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus("Decisions: fallbacks must be valid JSON"), status_code=302,
            )
        from backend.app.services.decisions import parse_fallbacks
        fallbacks, fallback_problems = parse_fallbacks(submitted_fallbacks, [*allowed, *upstreams])
        if fallback_problems:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus("Decisions fallbacks: " + "; ".join(fallback_problems)[:300]),
                status_code=302,
            )
        if not default_model or default_model not in [*allowed, *upstreams]:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus(
                    "Decisions default model must be one of the vLLM models or upstream servers"),
                status_code=302,
            )
        # Auto mode on /v1/messages: the decision model that picks the
        # answering model. Unset means the default model (see
        # services/decisions/__init__.py).
        auto_model = form.get("decisions_auto_model", "").strip()
        if auto_model and auto_model not in [*allowed, *upstreams]:
            return RedirectResponse(
                url="/admin/settings?error=" + quote_plus(
                    "Decisions auto model must be one of the vLLM models or upstream servers"),
                status_code=302,
            )
        await crud.set_config(db, "decisions.enabled", enabled, description="EXPERIMENTAL System One API on/off")
        await crud.set_config(
            db, "decisions.default_model", default_model,
            description="Model a System One request gets for jev-latest or no model",
        )
        await crud.set_config(
            db, "decisions.auto_model", auto_model or None,
            description="Decision model that answers auto requests on /v1/messages (empty = the default model)",
        )
        await crud.set_config(
            db, "decisions.allowed_models", allowed,
            description="vLLM chat models scored by one-token letter likelihood",
        )
        await crud.set_config(
            db, "decisions.upstreams", upstreams_value,
            description="Model names served by their own System One server (e.g. Laya): name -> {url, api_key, model}",
        )
        await crud.set_config(
            db, "decisions.permutations", tuning["permutations"],
            description="Option orders scored and averaged per question type (letter scoring on vLLM models)",
        )
        await crud.set_config(
            db, "decisions.temperature", tuning["temperature"],
            description="Temperature applied to each question type's probabilities (letter scoring on vLLM models)",
        )
        await crud.set_config(
            db, "decisions.fallbacks", fallbacks,
            description="Model that answers instead when a decisions model is not working: name -> name",
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_decisions", entity_type="config",
            # Names only: an upstream entry carries a credential.
            detail=(f"enabled={enabled} default={default_model} auto={auto_model or '(default)'} "
                    f"vllm={allowed} upstreams={sorted(upstreams)} "
                    f"permutations={tuning['permutations']} temperature={tuning['temperature']} fallbacks={fallbacks}"),
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=decisions_updated", status_code=302)

    elif action == "set_extract":
        # System One: Extract (services/extract, api/extract_api.py). Off by default.
        from backend.app.services.decisions.upstream import restore_keys
        from backend.app.services.extract import MAX_FIELDS, MAX_STATE_CHARS, parse_fallbacks
        from backend.app.services.extract.upstream import parse_extract_upstreams

        def _fail(message: str):
            return RedirectResponse(url="/admin/settings?error=" + quote_plus("Extraction: " + message[:300]),
                                    status_code=302)

        enabled = form.get("extract_enabled") == "on"
        diagnostics = form.get("extract_diagnostics") == "on"
        default_model = form.get("extract_default_model", "").strip()
        raw_upstreams = form.get("extract_upstreams", "").strip()
        try:
            upstreams_value = json.loads(raw_upstreams) if raw_upstreams else {}
        except ValueError:
            return _fail("servers must be valid JSON")
        # The form shows a placeholder instead of each stored key; put the real keys back.
        upstreams_value, key_problems = restore_keys(
            upstreams_value, await crud.get_config_json(db, "extract.upstreams", {}) or {},
        )
        upstreams, problems = parse_extract_upstreams(upstreams_value)
        problems = key_problems + problems
        if problems:
            return _fail("servers: " + "; ".join(problems))
        raw_fallbacks = form.get("extract_fallbacks", "").strip()
        try:
            submitted_fallbacks = json.loads(raw_fallbacks) if raw_fallbacks else {}
        except ValueError:
            return _fail("fallbacks must be valid JSON")
        fallbacks, fallback_problems = parse_fallbacks(submitted_fallbacks, upstreams)
        if fallback_problems:
            return _fail("fallbacks: " + "; ".join(fallback_problems))
        if upstreams and default_model not in upstreams:
            return _fail("the default model must be one of the servers")
        if enabled and not upstreams:
            return _fail("add at least one server before enabling the API")
        limits = {}
        for field_name, low, high in (("max_state_chars", 1, MAX_STATE_CHARS), ("max_fields", 1, MAX_FIELDS),
                                      ("backend_concurrency", 1, 64)):
            raw_value = (form.get(f"extract_{field_name}") or "").strip()
            try:
                limits[field_name] = int(raw_value)
            except ValueError:
                return _fail(f"{field_name.replace('_', ' ')} must be a whole number")
            if not low <= limits[field_name] <= high:
                return _fail(f"{field_name.replace('_', ' ')} must be between {low} and {high}")
        await crud.set_config(db, "extract.enabled", enabled, description="System One: Extract API on/off")
        await crud.set_config(db, "extract.default_model", default_model or "clairic",
                              description="Extraction model for extract-latest or no model")
        await crud.set_config(
            db, "extract.upstreams", upstreams_value,
            description="Extraction servers: name -> {url, api_key, model, timeout, images, documents}",
        )
        await crud.set_config(db, "extract.fallbacks", fallbacks,
                              description="Extraction model that answers instead when one is not working")
        await crud.set_config(db, "extract.max_state_chars", limits["max_state_chars"],
                              description="Longest extraction state, in characters")
        await crud.set_config(db, "extract.max_fields", limits["max_fields"],
                              description="Most fields in one extraction request")
        await crud.set_config(db, "extract.backend_concurrency", limits["backend_concurrency"],
                              description="Extraction requests one app worker sends one server at a time")
        await crud.set_config(db, "extract.diagnostics", diagnostics,
                              description="Keep the runtime's diagnostic keys in extraction answers")
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_extract", entity_type="config",
            # Names only: a server entry carries a credential.
            detail=(f"enabled={enabled} default={default_model} servers={sorted(upstreams)} fallbacks={fallbacks} "
                    f"limits={limits} diagnostics={diagnostics}"),
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=extract_updated", status_code=302)

    elif action == "set_auto_enrich":
        val = form.get("auto_enrich") == "on"
        await crud.set_config(
            db, "catalog.auto_enrich", val,
            description="Enable automatic model description enrichment"
        )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_auto_enrich",
            entity_type="config", detail=f"auto_enrich={val}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=auto_enrich_updated", status_code=302)

    elif action == "set_enrich_config":
        model_name = form.get("enrich_model", "").strip()
        api_key_val = form.get("enrich_api_key", "").strip()
        brave_key_val = form.get("brave_api_key", "").strip()
        await crud.set_config(
            db, "catalog.enrich_model", model_name,
            description="Model used for auto-enrichment LLM calls"
        )
        if api_key_val:
            await crud.set_config(
                db, "catalog.enrich_api_key", api_key_val,
                description="API key for internal MindRouter enrichment calls"
            )
        if brave_key_val:
            await crud.set_config(
                db, "catalog.brave_api_key", brave_key_val,
                description="Brave Search API key for enrichment (overrides env var)"
            )
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_enrich_config",
            entity_type="config", detail=f"enrich_model={model_name}", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=enrich_config_updated", status_code=302)

    elif action == "set_agreement":
        text = form.get("agreement_text", "").strip()
        if not text:
            return RedirectResponse(url="/admin/settings?error=Agreement+text+cannot+be+empty", status_code=302)
        bump = form.get("bump_version") == "on"
        await crud.set_agreement_text(db, text, bump_version=bump)
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_agreement",
            entity_type="config", detail=f"bump_version={bump}", ip_address=_ip,
        )
        await db.commit()
        msg = "agreement_updated_and_bumped" if bump else "agreement_updated"
        return RedirectResponse(url=f"/admin/settings?success={msg}", status_code=302)

    elif action == "set_email_config":
        from backend.app.services import email_service
        keys_map = {
            "smtp_host": ("email.smtp_host", "SMTP server hostname"),
            "smtp_port": ("email.smtp_port", "SMTP server port"),
            "smtp_username": ("email.smtp_username", "SMTP username"),
            "smtp_password": ("email.smtp_password", "SMTP password"),
            "smtp_default_sender": ("email.default_sender", "Default sender address"),
            "smtp_test_address": ("email.test_address", "Test recipient address"),
            "smtp_blog_sender": ("email.blog_sender", "Blog notification sender address"),
        }
        for field, (config_key, desc) in keys_map.items():
            val = form.get(field, "").strip()
            # Skip empty password field (keep existing)
            if field == "smtp_password" and not val:
                continue
            await crud.set_config(db, config_key, val, description=desc)
        # TLS is a checkbox
        use_tls = form.get("smtp_use_tls") == "on"
        await crud.set_config(db, "email.use_tls", use_tls, description="Use TLS for SMTP")
        await crud.log_admin_action(
            db, user_id=user_id, action="settings.set_email_config",
            entity_type="config", ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/settings?success=email_config_updated", status_code=302)

    elif action == "test_email":
        from backend.app.services import email_service
        smtp_config = await email_service.get_smtp_config(db)
        if not email_service.is_smtp_configured(smtp_config):
            return RedirectResponse(url="/admin/settings?error=SMTP+not+configured", status_code=302)
        test_addr = smtp_config.get("test_address") or smtp_config.get("default_sender")
        if not test_addr:
            return RedirectResponse(url="/admin/settings?error=No+test+address+configured", status_code=302)
        try:
            smtp = await email_service._open_smtp(smtp_config)
            try:
                await email_service._send_one(
                    smtp, smtp_config["default_sender"], test_addr,
                    "MindRouter Test Email",
                    email_service._wrap_html("<p>This is a test email from MindRouter.</p>", base_url=await email_service.get_base_url(db)),
                )
            finally:
                await smtp.quit()
            return RedirectResponse(url=f"/admin/settings?success=test_email_sent", status_code=302)
        except Exception as e:
            return RedirectResponse(url=f"/admin/settings?error={quote_plus(str(e))}", status_code=302)

    return RedirectResponse(url="/admin/settings?error=Unknown+action", status_code=302)


# ------------------------------------------------------------------
# UI Branding / Theming
# ------------------------------------------------------------------


@dashboard_router.get("/branding/asset/{filename}")
async def branding_asset(filename: str):
    """Serve an uploaded branding asset (logo/favicon).

    Public (no auth) so logos render on the login page. Long-lived cache: the
    filename carries a random token that changes whenever the asset is replaced.
    """
    # Validate the name (rejects separators / leading dot / missing file) via
    # asset_path, then serve a path rebuilt INLINE from clean components — the
    # config storage dir + os.path.basename(filename) — so the tainted param
    # never reaches FileResponse.
    if not branding_service.asset_path(filename):
        raise HTTPException(status_code=404, detail="Not found")
    safe_path = os.path.join(branding_service.storage_dir(), os.path.basename(filename))
    return FileResponse(
        safe_path,
        media_type=branding_service.content_type_for(filename),
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@dashboard_router.get("/admin/branding", response_class=HTMLResponse)
async def admin_branding(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin UI branding / theming page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    brand = await branding_service.load_branding(db)
    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/branding.html",
        {
            "request": request,
            "user": user,
            **masq,
            "brand": brand,
            "defaults": branding_service.DEFAULTS,
            "max_logo_mb": get_settings().branding_max_logo_mb,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/branding")
async def admin_branding_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle branding form submissions (identity, colors, logo/favicon, reset)."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action")
    _ip = get_client_ip(request)
    max_bytes = get_settings().branding_max_logo_mb * 1024 * 1024

    async def _finish(detail: str, redirect: str):
        await crud.log_admin_action(
            db, user_id=user_id, action=f"branding.{action}",
            entity_type="config", detail=detail, ip_address=_ip,
        )
        await db.commit()
        # Refresh this worker's cache immediately; other workers pick it up via
        # the background refresh loop within a few seconds.
        await branding_service.refresh_branding_cache(db)
        return RedirectResponse(url=redirect, status_code=302)

    if action == "save_identity":
        app_name = (form.get("app_name") or "").strip()
        org_name = (form.get("org_name") or "").strip()
        tagline = (form.get("tagline") or "").strip()
        primary_light = (form.get("primary_light") or "").strip()
        primary_dark = (form.get("primary_dark") or "").strip()
        headline_color = (form.get("headline_color") or "").strip()
        footer_note = (form.get("footer_note") or "").strip()
        footer_note_url = (form.get("footer_note_url") or "").strip()
        if app_name and len(app_name) > 80:
            return RedirectResponse(url="/admin/branding?error=Name+too+long+(max+80)", status_code=302)
        if org_name and len(org_name) > 120:
            return RedirectResponse(url="/admin/branding?error=Organization+name+too+long+(max+120)", status_code=302)
        if len(tagline) > 160:
            return RedirectResponse(url="/admin/branding?error=Tagline+too+long+(max+160)", status_code=302)
        if primary_light and not branding_service.is_valid_hex(primary_light):
            return RedirectResponse(url="/admin/branding?error=Invalid+light+color", status_code=302)
        if primary_dark and not branding_service.is_valid_hex(primary_dark):
            return RedirectResponse(url="/admin/branding?error=Invalid+dark+color", status_code=302)
        if headline_color and not branding_service.is_valid_hex(headline_color):
            return RedirectResponse(url="/admin/branding?error=Invalid+headline+color", status_code=302)
        if len(footer_note) > 120:
            return RedirectResponse(url="/admin/branding?error=Footer+attribution+too+long+(max+120)", status_code=302)
        if len(footer_note_url) > 300:
            return RedirectResponse(url="/admin/branding?error=Footer+attribution+link+too+long+(max+300)", status_code=302)
        if footer_note_url and not branding_service.safe_link(footer_note_url):
            return RedirectResponse(
                url="/admin/branding?error=Footer+link+must+start+with+http://,+https://,+or+/",
                status_code=302,
            )

        await crud.set_config(db, branding_service.KEY_APP_NAME, app_name,
                              description="Branding: application/organization name")
        await crud.set_config(db, branding_service.KEY_ORG_NAME, org_name,
                              description="Branding: institution name for SSO sign-in wording")
        await crud.set_config(db, branding_service.KEY_TAGLINE, tagline,
                              description="Branding: tagline / subtitle")
        await crud.set_config(db, branding_service.KEY_PRIMARY_LIGHT, primary_light,
                              description="Branding: accent color (light theme)")
        await crud.set_config(db, branding_service.KEY_PRIMARY_DARK, primary_dark,
                              description="Branding: accent color (dark theme)")
        await crud.set_config(db, branding_service.KEY_HEADLINE_COLOR, headline_color,
                              description="Branding: headline/heading text color")
        await crud.set_config(db, branding_service.KEY_FOOTER_NOTE, footer_note,
                              description="Branding: footer attribution text ('' hides the line)")
        await crud.set_config(db, branding_service.KEY_FOOTER_NOTE_URL, footer_note_url,
                              description="Branding: footer attribution link target")
        return await _finish(f"app_name={app_name}", "/admin/branding?success=identity_updated")

    elif action in ("upload_logo_light", "upload_logo_dark", "upload_favicon", "upload_email_logo"):
        slot = {"upload_logo_light": "logo_light",
                "upload_logo_dark": "logo_dark",
                "upload_favicon": "favicon",
                "upload_email_logo": "email_logo"}[action]
        key = {"logo_light": branding_service.KEY_LOGO_LIGHT,
               "logo_dark": branding_service.KEY_LOGO_DARK,
               "favicon": branding_service.KEY_FAVICON,
               "email_logo": branding_service.KEY_EMAIL_LOGO}[slot]
        upload = form.get(slot)
        if not upload or not hasattr(upload, "read"):
            return RedirectResponse(url="/admin/branding?error=No+file+uploaded", status_code=302)
        data = await upload.read()
        if not data:
            return RedirectResponse(url="/admin/branding?error=Empty+file", status_code=302)
        if len(data) > max_bytes:
            return RedirectResponse(
                url=f"/admin/branding?error=File+too+large+(max+{get_settings().branding_max_logo_mb}+MB)",
                status_code=302,
            )
        try:
            stored = branding_service.save_asset(slot, upload.filename or "", data)
        except ValueError as exc:
            return RedirectResponse(url=f"/admin/branding?error={quote_plus(str(exc))}", status_code=302)
        # Remove the previously stored file, if any.
        old = await crud.get_config_json(db, key, None)
        if old and old != stored:
            branding_service.delete_asset(old)
        await crud.set_config(db, key, stored, description=f"Branding: {slot} asset filename")
        return await _finish(f"{slot}={stored}", f"/admin/branding?success={slot}_updated")

    elif action in ("remove_logo_light", "remove_logo_dark", "remove_favicon", "remove_email_logo"):
        slot = {"remove_logo_light": "logo_light",
                "remove_logo_dark": "logo_dark",
                "remove_favicon": "favicon",
                "remove_email_logo": "email_logo"}[action]
        key = {"logo_light": branding_service.KEY_LOGO_LIGHT,
               "logo_dark": branding_service.KEY_LOGO_DARK,
               "favicon": branding_service.KEY_FAVICON,
               "email_logo": branding_service.KEY_EMAIL_LOGO}[slot]
        old = await crud.get_config_json(db, key, None)
        if old:
            branding_service.delete_asset(old)
        await crud.set_config(db, key, "", description=f"Branding: {slot} asset filename")
        return await _finish(f"removed {slot}", f"/admin/branding?success={slot}_removed")

    elif action == "reset_all":
        # Delete uploaded files, then clear every branding.* key.
        for key in (branding_service.KEY_LOGO_LIGHT, branding_service.KEY_LOGO_DARK,
                    branding_service.KEY_FAVICON, branding_service.KEY_EMAIL_LOGO):
            old = await crud.get_config_json(db, key, None)
            if old:
                branding_service.delete_asset(old)
        for key in (branding_service.KEY_APP_NAME, branding_service.KEY_ORG_NAME,
                    branding_service.KEY_TAGLINE,
                    branding_service.KEY_PRIMARY_LIGHT, branding_service.KEY_PRIMARY_DARK,
                    branding_service.KEY_HEADLINE_COLOR,
                    branding_service.KEY_LOGO_LIGHT, branding_service.KEY_LOGO_DARK,
                    branding_service.KEY_FAVICON, branding_service.KEY_EMAIL_LOGO):
            await crud.set_config(db, key, "", description="Branding: reset to default")
        # Footer attribution uses "" to mean "hidden", so clearing it that way
        # would not be a *reset*. Store JSON null instead → get_config_json()
        # returns None → _build_view falls back to the shipped DEFAULTS.
        for key in (branding_service.KEY_FOOTER_NOTE, branding_service.KEY_FOOTER_NOTE_URL):
            await crud.set_config(db, key, None, description="Branding: reset to default")
        return await _finish("reset all branding", "/admin/branding?success=reset")

    return RedirectResponse(url="/admin/branding?error=Unknown+action", status_code=302)


async def _init_tz_cache(db: AsyncSession) -> None:
    """Load timezone from DB into cache. Call at startup or first request."""
    tz_name = await crud.get_config_json(db, "app.timezone", "America/Los_Angeles")
    _refresh_tz_cache_sync(tz_name)


# ------------------------------------------------------------------
# Data Retention
# ------------------------------------------------------------------


@dashboard_router.get("/admin/retention", response_class=HTMLResponse)
async def admin_retention(
    request: Request,
    tab: str = "policies",
    page: int = 1,
    category: str = "requests",
    model_filter: Optional[str] = None,
    user_id_filter: Optional[str] = None,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin data retention page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services.retention import (
        browse_archive,
        get_app_db_counts,
        get_archive_stats,
        get_retention_config,
        is_retention_running,
    )
    from backend.app.settings import get_settings

    parsed_uid = int(user_id_filter) if user_id_filter and user_id_filter.strip().isdigit() else None
    settings = get_settings()
    archive_configured = settings.archive_database_url is not None

    config = await get_retention_config(db)
    app_counts = await get_app_db_counts(db)
    retention_running = await is_retention_running()

    archive_stats = None
    browse_rows = []
    browse_total = 0

    if archive_configured:
        if tab == "stats" or tab == "browse":
            try:
                from backend.app.db.session import get_archive_db_context
                async with get_archive_db_context() as archive_db:
                    if tab == "stats":
                        archive_stats = await get_archive_stats(archive_db)
                    elif tab == "browse":
                        archive_stats = await get_archive_stats(archive_db)
                        browse_rows, browse_total = await browse_archive(
                            archive_db, category, page, 50,
                            model_filter=model_filter,
                            user_id_filter=parsed_uid,
                        )
            except Exception as e:
                error = f"Archive DB error: {e}"

    total_pages = max(1, (browse_total + 49) // 50)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/retention.html",
        {
            "request": request,
            "user": user,
            **masq,
            "tab": tab,
            "config": config,
            "app_counts": app_counts,
            "archive_configured": archive_configured,
            "retention_running": retention_running,
            "archive_stats": archive_stats,
            "browse_rows": browse_rows,
            "browse_total": browse_total,
            "browse_category": category,
            "model_filter": model_filter or "",
            "user_id_filter": user_id_filter or "",
            "page": page,
            "total_pages": total_pages,
            "success": success,
            "error": error,
        },
    )


@dashboard_router.post("/admin/retention")
async def admin_retention_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle retention form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    action = form.get("action")

    if action == "update_policies":
        from backend.app.services.retention import save_retention_config

        updates = {}
        for key in [
            "retention.requests.tier1_days",
            "retention.requests.tier2_days",
            "retention.chat.tier1_days",
            "retention.chat.tier2_days",
            "retention.telemetry.tier1_days",
            "retention.telemetry.tier2_days",
            "retention.request_images_days",
            "retention.responses_store_days",
            "retention.conversations_days",
            "retention.dlp_alerts_days",
            "retention.web_search_logs_days",
            "retention.user_meshes_days",
            "retention.cleanup_interval",
            "retention.batch_size",
        ]:
            val = form.get(key)
            if val is not None:
                try:
                    updates[key] = int(val)
                except ValueError:
                    pass

        await save_retention_config(db, updates)
        await crud.log_admin_action(
            db, user_id=user_id, action="retention.update_policies",
            entity_type="config", after_value=updates,
            ip_address=get_client_ip(request),
        )
        await db.commit()
        return RedirectResponse(
            url="/admin/retention?success=policies_updated", status_code=302
        )

    elif action == "run_now":
        from backend.app.services.retention import (
            is_retention_running,
            try_run_retention_with_lock,
        )

        # Refuse if a cycle is already running anywhere in the cluster.
        # The background task also re-checks via GET_LOCK to close the
        # race window between this probe and task start.
        if await is_retention_running():
            return RedirectResponse(
                url="/admin/retention?error=retention_already_running",
                status_code=302,
            )

        async def _run_manual_retention() -> None:
            try:
                await try_run_retention_with_lock("manual")
            except Exception:
                logger.exception("retention_manual_cycle_error")

        # Run in background so the redirect completes quickly.  Keep a
        # strong reference in _background_tasks so the event loop's
        # weak reference doesn't let the task get GC'd mid-run.
        task = asyncio.create_task(_run_manual_retention())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="retention.run_now",
                entity_type="config",
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(
            url="/admin/retention?success=retention_triggered", status_code=302
        )

    elif action == "purge":
        from backend.app.services.retention import (
            PURGE_CATEGORIES,
            is_retention_running,
            try_run_purge_with_lock,
        )

        # Server-side verification step: the GUI modal requires typing
        # PURGE; re-check here so the modal cannot be bypassed.
        if form.get("confirm_text") != "PURGE":
            return RedirectResponse(
                url="/admin/retention?tab=purge&error=Confirmation+text+did+not+match",
                status_code=302,
            )
        category = form.get("purge_category", "")
        if category not in PURGE_CATEGORIES:
            return RedirectResponse(
                url="/admin/retention?tab=purge&error=Unknown+purge+category",
                status_code=302,
            )
        try:
            days = int(form.get("purge_days", ""))
        except ValueError:
            days = -1
        if days < 0:
            return RedirectResponse(
                url="/admin/retention?tab=purge&error=Days+must+be+0+or+more",
                status_code=302,
            )

        if await is_retention_running():
            return RedirectResponse(
                url="/admin/retention?tab=purge&error=retention_already_running",
                status_code=302,
            )

        async def _run_manual_purge() -> None:
            try:
                await try_run_purge_with_lock(category, days, "manual_purge")
            except Exception:
                logger.exception("retention_manual_purge_error")

        task = asyncio.create_task(_run_manual_purge())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db, user_id=user_id, action="retention.purge",
                entity_type="config",
                after_value={"category": category, "older_than_days": days},
                ip_address=get_client_ip(request),
            )
            await audit_db.commit()
        return RedirectResponse(
            url="/admin/retention?tab=purge&success=purge_triggered", status_code=302
        )

    return RedirectResponse(
        url="/admin/retention?error=Unknown+action", status_code=302
    )


# ---------------------------------------------------------------------------
# Backup & Restore
# ---------------------------------------------------------------------------


@dashboard_router.get("/admin/backup", response_class=HTMLResponse)
async def admin_backup(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin backup & restore page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/backup.html",
        {
            "request": request,
            "user": user,
            **masq,
            # Derived exactly as admin_backup_export derives `redact`, from the
            # real session user.  masq["is_read_only"] describes the EFFECTIVE
            # user, so under masquerade it would promise a redacted download
            # while the export — keyed off the real admin — returns a full one.
            "export_is_redacted": not user.group.is_admin,
            "success": success,
            "error": error,
            "restore_summary": None,
        },
    )


@dashboard_router.get("/admin/backup/export")
async def admin_backup_export(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Download a JSON backup of all configuration tables."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Full admins get a restorable dump, credentials included.  Read-only
    # auditors get the same configuration with credential material nulled:
    # local-account password hashes, API key hashes, and secret-valued
    # app_config rows (SMTP password, provider API keys — several of which are
    # directly usable, not hashes).  Oversight does not require the secrets.
    redact = not user.group.is_admin

    data = await crud.export_config_tables(db, redact_secrets=redact)
    content = json.dumps(data, indent=2, ensure_ascii=False)
    date_str = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = "-redacted" if redact else ""
    filename = f"mindrouter-config{suffix}-{date_str}.json"

    await crud.log_admin_action(
        db, user_id=user.id, action="backup.export", entity_type="config",
        detail=f"Configuration backup downloaded ({'redacted' if redact else 'full'})",
        ip_address=get_client_ip(request),
    )
    await db.commit()

    return StreamingResponse(
        iter([content]),
        media_type="application/json",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@dashboard_router.post("/admin/backup/restore", response_class=HTMLResponse)
async def admin_backup_restore(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Restore configuration from an uploaded JSON backup file."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    form = await request.form()
    backup_file = form.get("backup_file")

    if not backup_file or not hasattr(backup_file, "read"):
        return templates.TemplateResponse(
            "admin/backup.html",
            {
                "request": request,
                "user": user,
                "success": None,
                "error": "No file uploaded.",
                "restore_summary": None,
            },
        )

    try:
        contents = await backup_file.read()
        data = json.loads(contents)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return templates.TemplateResponse(
            "admin/backup.html",
            {
                "request": request,
                "user": user,
                "success": None,
                "error": f"Invalid JSON file: {exc}",
                "restore_summary": None,
            },
        )

    if "metadata" not in data:
        return templates.TemplateResponse(
            "admin/backup.html",
            {
                "request": request,
                "user": user,
                "success": None,
                "error": "Invalid backup file: missing metadata section.",
                "restore_summary": None,
            },
        )

    try:
        summary = await crud.import_config_tables(db, data)
        await crud.log_admin_action(
            db, user_id=user_id, action="backup.restore",
            entity_type="config",
            detail=f"restored from uploaded backup",
            ip_address=get_client_ip(request),
        )
        await db.commit()
    except crud.RedactedBackupError as exc:
        return templates.TemplateResponse(
            "admin/backup.html",
            {
                "request": request,
                "user": user,
                "success": None,
                "error": str(exc),
                "restore_summary": None,
            },
        )
    except Exception:
        # Never surface the exception text: this path inserts uploaded rows, so
        # a DBAPIError stringifies its bound parameters — including password
        # hashes — into the page.
        logger.exception("backup_restore_failed")
        return templates.TemplateResponse(
            "admin/backup.html",
            {
                "request": request,
                "user": user,
                "success": None,
                "error": "Restore failed — see the server log for details.",
                "restore_summary": None,
            },
        )

    total_inserted = sum(v["inserted"] for v in summary.values())
    return templates.TemplateResponse(
        "admin/backup.html",
        {
            "request": request,
            "user": user,
            "success": f"Restore complete — {total_inserted} rows inserted.",
            "error": None,
            "restore_summary": summary,
        },
    )


# ── Queue Monitor ──────────────────────────────────────────
@dashboard_router.get("/admin/queue", response_class=HTMLResponse)
async def admin_queue(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin queue monitor page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    return templates.TemplateResponse(
        "admin/queue.html",
        {"request": request, "user": user},
    )


# ---- Web Search Config ----


@dashboard_router.get("/admin/search-config")
async def admin_search_config(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    test_count: Optional[int] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Admin web search configuration page."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.has_admin_read):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services.search.registry import (
        get_search_config,
        list_providers,
        PROVIDERS,
    )

    config = await get_search_config(db)

    # Run health checks for all providers
    health_checks = []
    for p in PROVIDERS.values():
        healthy, message = await p.health_check(config)
        health_checks.append({
            "name": p.display_name,
            "key": p.provider_key,
            "healthy": healthy,
            "message": message,
        })

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/search_config.html",
        {
            "request": request,
            "user": user,
            **masq,
            "search_enabled": config.get("search.enabled", True),
            "active_provider": config.get("search.provider", "brave"),
            "max_results": config.get("search.max_results", 10),
            "quota_tokens": config.get("search.quota_tokens_per_request", 50),
            "brave_api_key": config.get("search.brave.api_key", ""),
            "brave_endpoint": config.get("search.brave.endpoint", ""),
            "searxng_endpoint": config.get("search.searxng.endpoint", ""),
            "providers": list_providers(),
            "health_checks": health_checks,
            "success": success,
            "error": error,
            "test_count": test_count,
            "test_results": None,
            "test_query": None,
        },
    )


@dashboard_router.post("/admin/search-config")
async def admin_search_config_post(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle search config form submissions."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    from backend.app.services.search.registry import (
        get_search_config,
        save_search_config,
        list_providers,
        PROVIDERS,
    )

    form = await request.form()
    action = form.get("action")
    _ip = get_client_ip(request)

    if action == "save_general":
        updates = {
            "search.enabled": bool(form.get("search_enabled")),
            "search.provider": form.get("provider", "brave"),
            "search.max_results": max(1, min(50, int(form.get("max_results", 10)))),
            "search.quota_tokens_per_request": max(0, min(10000, int(form.get("quota_tokens", 50)))),
        }
        await save_search_config(db, updates)
        await crud.log_admin_action(
            db, user_id=user_id, action="search_config.save_general",
            entity_type="config", after_value=updates, ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/search-config?success=settings_updated", status_code=302)

    elif action == "save_brave":
        updates = {
            "search.brave.endpoint": form.get("brave_endpoint", "").strip()
                or "https://api.search.brave.com/res/v1/web/search",
        }
        # Blank = keep current: the form no longer round-trips the key, since
        # type="password" hides it on screen but not in page source, and this
        # page is readable by read-only auditors.
        brave_key = form.get("brave_api_key", "").strip()
        if brave_key:
            updates["search.brave.api_key"] = brave_key
        elif form.get("clear_brave_api_key") == "on":
            updates["search.brave.api_key"] = ""
        await save_search_config(db, updates)
        await crud.log_admin_action(
            db, user_id=user_id, action="search_config.save_brave",
            entity_type="config",
            after_value={"endpoint": updates["search.brave.endpoint"]},
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/search-config?success=provider_updated", status_code=302)

    elif action == "save_searxng":
        updates = {
            "search.searxng.endpoint": form.get("searxng_endpoint", "").strip(),
        }
        await save_search_config(db, updates)
        await crud.log_admin_action(
            db, user_id=user_id, action="search_config.save_searxng",
            entity_type="config",
            after_value=updates,
            ip_address=_ip,
        )
        await db.commit()
        return RedirectResponse(url="/admin/search-config?success=provider_updated", status_code=302)

    elif action == "test_search":
        test_query = form.get("test_query", "").strip()
        if not test_query:
            return RedirectResponse(url="/admin/search-config?error=Empty+query", status_code=302)

        config = await get_search_config(db)
        provider_key = config.get("search.provider", "brave")
        provider = PROVIDERS.get(provider_key)

        if not provider:
            return RedirectResponse(
                url="/admin/search-config?error=Unknown+provider", status_code=302
            )

        try:
            # Audited like every other search path: an admin test query still
            # sends text to a third party, so it belongs in the log.
            from backend.app.db.models import WebSearchSource
            from backend.app.services.search.audit import run_logged_search

            results = await run_logged_search(
                db,
                test_query,
                source=WebSearchSource.ADMIN_TEST.value,
                max_results=int(config.get("search.max_results", 5)),
                config=config,
                provider=provider,
                user_id=user.id,
                client_ip=get_client_ip(request),
            )
        except Exception as e:
            return RedirectResponse(
                url=f"/admin/search-config?error={str(e)[:100]}", status_code=302
            )

        # Re-render page with test results inline
        health_checks = []
        for p in PROVIDERS.values():
            healthy, message = await p.health_check(config)
            health_checks.append({
                "name": p.display_name,
                "key": p.provider_key,
                "healthy": healthy,
                "message": message,
            })

        masq = await _admin_masquerade_context(request, user, db)
        return templates.TemplateResponse(
            "admin/search_config.html",
            {
                "request": request,
                "user": user,
                **masq,
                "search_enabled": config.get("search.enabled", True),
                "active_provider": config.get("search.provider", "brave"),
                "max_results": config.get("search.max_results", 10),
                "quota_tokens": config.get("search.quota_tokens_per_request", 50),
                "brave_api_key": config.get("search.brave.api_key", ""),
                "brave_endpoint": config.get("search.brave.endpoint", ""),
                "searxng_endpoint": config.get("search.searxng.endpoint", ""),
                "providers": list_providers(),
                "health_checks": health_checks,
                "success": f"test_ok",
                "error": None,
                "test_count": len(results),
                "test_results": [r.to_dict() for r in results],
                "test_query": test_query,
            },
        )

    return RedirectResponse(url="/admin/search-config", status_code=302)


# ---------------------------------------------------------------------------
# Device Linking Routes
# ---------------------------------------------------------------------------


# Where to go after signing in. Read by /dashboard, which every sign-in (local or
# SSO) and the use agreement end at, so no login path has to carry it.
_DEVICE_LINK_COOKIE = "mindrouter_device_link"
_DEVICE_LINK_TOKEN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _login_for_device_link(approval_token: str) -> Response:
    """Send an anonymous visitor to sign in, remembering the request."""
    response = RedirectResponse(url="/login", status_code=302)
    if _DEVICE_LINK_TOKEN.fullmatch(approval_token):
        settings = get_settings()
        response.set_cookie(
            key=_DEVICE_LINK_COOKIE,
            value=approval_token,
            httponly=True,
            samesite="lax",
            secure=settings.session_cookie_secure,
            max_age=600,
        )
    return response


def _resume_device_link(request: Request) -> Optional[Response]:
    """A redirect to the device link the visitor was sent to sign in for. Only
    a token is taken from the cookie, so it cannot redirect anywhere else."""
    token = request.cookies.get(_DEVICE_LINK_COOKIE)
    if not token:
        return None
    if not _DEVICE_LINK_TOKEN.fullmatch(token):
        return None
    response = RedirectResponse(url=f"/dashboard/device-link/{token}", status_code=302)
    response.delete_cookie(key=_DEVICE_LINK_COOKIE)
    return response


def _device_link_page(request: Request, page: str, status_code: int = 200, **context) -> Response:
    return templates.TemplateResponse(
        f"device_link_{page}.html", {"request": request, **context}, status_code=status_code
    )


async def _reviewable_device_link(request: Request, db, approval_token: str, for_update: bool = False):
    """(request row, None) while it can still be reviewed, else (None, page)."""
    from backend.app.api.device_linking import is_past

    req = await crud.get_device_link_request_by_token(db, approval_token, for_update=for_update)
    if not req:
        return None, _device_link_page(
            request, "error", status_code=404, error="This device link request does not exist."
        )
    if req.status == DeviceLinkRequestStatus.PENDING and is_past(req.expires_at):
        await crud.expire_device_link_request(db, req.id)
        await db.commit()
        return None, _device_link_page(request, "expired", device_name=req.device_name)
    if req.status != DeviceLinkRequestStatus.PENDING:
        return None, _device_link_page(request, req.status.value, device_name=req.device_name)
    return req, None


@dashboard_router.get("/dashboard/device-link/{approval_token}")
async def device_link_approval_page(
    request: Request,
    approval_token: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Show the device link approval page, signing the visitor in first."""
    user_id = get_session_user_id(request)
    user = await crud.get_user_by_id(db, user_id) if user_id else None
    if not user:
        return _login_for_device_link(approval_token)

    req, page = await _reviewable_device_link(request, db, approval_token)
    if page:
        return page
    return _device_link_page(
        request, "approval", user=user, req=req, approval_token=approval_token
    )


@dashboard_router.post("/dashboard/device-link/{approval_token}/approve")
async def approve_device_link(
    request: Request,
    approval_token: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Approve a device link request. The client then claims its own key, so
    the key is neither created nor shown here."""
    from backend.app.api.device_linking import DEVICE_LINK_CLAIM_SECONDS

    user_id = get_session_user_id(request)
    user = await crud.get_user_by_id(db, user_id) if user_id else None
    if not user:
        return _login_for_device_link(approval_token)

    req, page = await _reviewable_device_link(request, db, approval_token, for_update=True)
    if page:
        return page

    # Checked again at claim time; here so the user hears about it.
    max_keys = user.group.max_api_keys if user.group else 16
    if await crud.count_user_active_api_keys(db, user_id) >= max_keys:
        return _device_link_page(
            request, "error", user=user,
            error="You have reached the maximum number of API keys. Please revoke an existing key first.",
        )

    device_name = req.device_name
    await crud.approve_device_link_request(
        db, req.id, user_id,
        claim_expires_at=datetime.now(timezone.utc) + timedelta(seconds=DEVICE_LINK_CLAIM_SECONDS),
    )
    await crud.log_admin_action(
        db, user_id=user_id, action="device_link.approve",
        entity_type="device_link_request", entity_id=str(req.id),
        ip_address=get_client_ip(request),
        detail=f"device_name={device_name}",
    )
    await db.commit()
    return _device_link_page(request, "approved", user=user, device_name=device_name)


@dashboard_router.post("/dashboard/device-link/{approval_token}/deny")
async def deny_device_link(
    request: Request,
    approval_token: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Deny a device link request."""
    user_id = get_session_user_id(request)
    if not user_id:
        return _login_for_device_link(approval_token)

    req, page = await _reviewable_device_link(request, db, approval_token, for_update=True)
    if page:
        return page

    device_name = req.device_name
    await crud.deny_device_link_request(db, req.id, user_id)
    await crud.log_admin_action(
        db, user_id=user_id, action="device_link.deny",
        entity_type="device_link_request", entity_id=str(req.id),
        ip_address=get_client_ip(request),
        detail=f"device_name={device_name}",
    )
    await db.commit()
    return _device_link_page(request, "denied", device_name=device_name)


# ---------------------------------------------------------------------------
# Admin: Device Link Apps Management
# ---------------------------------------------------------------------------


@dashboard_router.get("/admin/device-link-apps", response_class=HTMLResponse)
async def admin_device_link_apps(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Manage allowed device link apps."""
    from backend.app.core.client_ip import get_client_ip

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get all allowed device apps
    apps = await crud.get_allowed_device_apps(db, active_only=False)

    masq = await _admin_masquerade_context(request, user, db)
    return templates.TemplateResponse(
        "admin/device_link_apps.html",
        {
            "request": request,
            "user": user,
            **masq,
            "apps": apps,
        },
    )


@dashboard_router.post("/admin/device-link-apps/create")
async def admin_create_device_link_app(
    request: Request,
    app_slug: str = Form(...),
    app_name: str = Form(...),
    description: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new allowed device link app."""
    from backend.app.core.client_ip import get_client_ip

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Check if slug already exists
    existing = await crud.get_allowed_device_app_by_slug(db, app_slug)
    if existing:
        return RedirectResponse(
            url=f"/admin/device-link-apps?error=slug_exists", status_code=302
        )

    # Create the app
    await crud.create_allowed_device_app(
        db=db,
        app_slug=app_slug,
        app_name=app_name,
        description=description.strip() or None,
        created_by=user_id,
    )

    await crud.log_admin_action(
        db, user_id=user_id, action="device_link_app.create",
        entity_type="allowed_device_app", entity_id=app_slug,
        ip_address=get_client_ip(request),
        detail=f"app_name={app_name}",
    )

    await db.commit()
    return RedirectResponse(url="/admin/device-link-apps?success=created", status_code=302)


@dashboard_router.post("/admin/device-link-apps/{app_id}/toggle")
async def admin_toggle_device_link_app(
    request: Request,
    app_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Toggle an allowed device link app's active status."""
    from backend.app.core.client_ip import get_client_ip

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get current app
    apps = await crud.get_allowed_device_apps(db, active_only=False)
    app = next((a for a in apps if a.id == app_id), None)
    if not app:
        return RedirectResponse(url="/admin/device-link-apps", status_code=302)

    # Toggle active status
    await crud.update_allowed_device_app(db, app_id, is_active=not app.is_active)

    await crud.log_admin_action(
        db, user_id=user_id, action="device_link_app.toggle",
        entity_type="allowed_device_app", entity_id=str(app_id),
        ip_address=get_client_ip(request),
        detail=f"app_slug={app.app_slug} is_active={not app.is_active}",
    )

    await db.commit()
    return RedirectResponse(url="/admin/device-link-apps?success=toggled", status_code=302)


@dashboard_router.post("/admin/device-link-apps/{app_id}/delete")
async def admin_delete_device_link_app(
    request: Request,
    app_id: int,
    db: AsyncSession = Depends(get_async_db),
):
    """Delete an allowed device link app."""
    from backend.app.core.client_ip import get_client_ip

    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)

    user = await crud.get_user_by_id(db, user_id)
    if not user or (not user.group or not user.group.is_admin):
        return RedirectResponse(url="/dashboard", status_code=302)

    # Get app before deleting
    apps = await crud.get_allowed_device_apps(db, active_only=False)
    app = next((a for a in apps if a.id == app_id), None)
    if not app:
        return RedirectResponse(url="/admin/device-link-apps", status_code=302)

    await crud.delete_allowed_device_app(db, app_id)

    await crud.log_admin_action(
        db, user_id=user_id, action="device_link_app.delete",
        entity_type="allowed_device_app", entity_id=str(app_id),
        ip_address=get_client_ip(request),
        detail=f"app_slug={app.app_slug}",
    )

    await db.commit()
    return RedirectResponse(url="/admin/device-link-apps?success=deleted", status_code=302)
