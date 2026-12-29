############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# rpm_limits.py: the one place a requests-per-minute limit is
#     resolved and enforced
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""How many requests per minute may this person send to this model?

The rule, first match wins:

1. the calling API key's own ``rpm_limit``, when it has one;
2. the model's limit (Admin > Models), which has the final say over 3-5;
3. a limit set for this person (``quotas.rpm_limit_override``);
4. the person's group (``groups.rpm_limit``);
5. the MindRouter-wide default (Admin > Groups).

``0`` means "no limit" at levels 2-5, as it does for token budgets, and an
unset level falls through to the next. Every limit is per person.

Counting. A model with its own limit is counted on its own, so a person's
requests to it neither use up nor are held back by the limit that covers the
rest of their traffic. That is what lets a small model allow more than the
group does. Everything else shares one count per person.

Nothing is copied. Before 2.9.138 the group's number was copied into each
``quotas`` row and had to be pushed again on every group edit, group move and
sign-in reclassification; each missed copy left someone on an old limit. The
limit is now read when the request arrives, so all of those just work.

The two settings live in ``app_config`` (``rate_limits.default_rpm``, a number;
``rate_limits.model_rpm``, ``{model name: limit}``). Model limits are keyed by
name rather than stored on the ``models`` rows because those rows are deleted
when a server stops reporting a model, which would silently drop the limit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from fastapi import HTTPException, status

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

DEFAULT_RPM_KEY = "rate_limits.default_rpm"
MODEL_RPM_KEY = "rate_limits.model_rpm"

# Used until an admin sets a default.
BUILTIN_DEFAULT_RPM = 60
NO_LIMIT = 0
# Fits the INT columns, and catches a pasted token budget.
MAX_RPM = 1_000_000

# Where a limit came from.
SOURCE_KEY = "api_key"
SOURCE_MODEL = "model"
SOURCE_USER = "user"
SOURCE_GROUP = "group"
SOURCE_DEFAULT = "default"


def _is_limit(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_RPM


@dataclass(frozen=True)
class RpmSettings:
    """The MindRouter-wide default and the per-model limits."""

    default: int = BUILTIN_DEFAULT_RPM
    # Keyed by the model name as the admin page shows it.
    models: Mapping[str, int] = field(default_factory=dict)

    def for_model(self, model: Optional[str]) -> Optional[int]:
        """The model's own limit, or None. Names match without regard to case,
        as they do when a request is routed."""
        if not model or not self.models:
            return None
        if model in self.models:
            return self.models[model]
        folded = model.casefold()
        return next((v for k, v in self.models.items() if k.casefold() == folded), None)


@dataclass(frozen=True)
class RpmRule:
    """The limit that applies to one request, and which count it goes into."""

    limit: int
    source: str
    bucket: str
    model: Optional[str] = None


def parse_settings(default: Any, models: Any) -> RpmSettings:
    """Build the settings from their stored values, skipping anything invalid:
    one bad entry must not disable the others."""
    if not _is_limit(default):
        if default is not None:
            logger.warning("rpm_default_invalid", value=str(default)[:50])
        default = BUILTIN_DEFAULT_RPM
    valid: dict[str, int] = {}
    if isinstance(models, dict):
        for name, limit in models.items():
            if name and _is_limit(limit):
                valid[name] = limit
            else:
                logger.warning("model_rpm_invalid", model=str(name)[:100], value=str(limit)[:50])
    return RpmSettings(default=default, models=valid)


def parse_rpm_field(raw: Optional[str], *, blank_ok: bool = True) -> Optional[int]:
    """Turn an admin form field into a limit.

    Blank means "not set here" (None), ``0`` means no limit. Anything else
    must be a whole number; a ValueError carries a message fit for the form.
    """
    text = str(raw or "").strip().replace(",", "").replace("_", "").replace(" ", "")
    if not text:
        if blank_ok:
            return None
        raise ValueError("RPM limit is required (0 means no limit)")
    if not (text.isascii() and text.isdigit()):
        raise ValueError(f"RPM limit must be a whole number, 0 for no limit (got {str(raw)[:30]!r})")
    value = int(text)
    if value > MAX_RPM:
        raise ValueError(f"RPM limit cannot be above {MAX_RPM:,} (use 0 for no limit)")
    return value


def general_rpm(user: Any, quota: Optional[Any], settings: RpmSettings) -> tuple[int, str]:
    """``(limit, source)`` for models without a limit of their own: the
    person's, else their group's, else the default. The user's ``group``
    relationship must be loaded."""
    override = getattr(quota, "rpm_limit_override", None) if quota is not None else None
    if override is not None:
        return int(override), SOURCE_USER
    group = getattr(user, "group", None)
    group_limit = getattr(group, "rpm_limit", None) if group is not None else None
    if group_limit is not None:
        return int(group_limit), SOURCE_GROUP
    return settings.default, SOURCE_DEFAULT


def _model_rule(user: Any, model: Optional[str], settings: RpmSettings) -> Optional[RpmRule]:
    limit = settings.for_model(model)
    if limit is None:
        return None
    return RpmRule(limit, SOURCE_MODEL, f"user:{user.id}:model:{model.casefold()}", model)


def resolve_rpm(
    user: Any, quota: Optional[Any], api_key: Optional[Any], model: Optional[str], settings: RpmSettings
) -> RpmRule:
    """The rule for one request. ``model`` is the real model name, not an alias."""
    everything = f"user:{user.id}"
    key_limit = getattr(api_key, "rpm_limit", None) if api_key is not None else None
    if key_limit:
        return RpmRule(int(key_limit), SOURCE_KEY, everything)
    rule = _model_rule(user, model, settings)
    if rule is not None:
        return rule
    limit, source = general_rpm(user, quota, settings)
    return RpmRule(limit, source, everything)


# --------------------------------------------------------------------------
# Settings, cached per worker like the gateway's other request-path settings.
# --------------------------------------------------------------------------

_SETTINGS_TTL_S = 30.0
_settings_cache: Optional[tuple[RpmSettings, float]] = None


async def load_rpm_settings(db: Any) -> RpmSettings:
    """Read the settings now, for a page that shows or edits them."""
    from backend.app.db import crud

    return parse_settings(
        await crud.get_config_json(db, DEFAULT_RPM_KEY, None),
        await crud.get_config_json(db, MODEL_RPM_KEY, None),
    )


async def get_rpm_settings() -> RpmSettings:
    """The settings, at most 30 seconds old."""
    global _settings_cache
    cached = _settings_cache
    now = time.monotonic()
    if cached is not None:
        if now - cached[1] < _SETTINGS_TTL_S:
            return cached[0]
        # This request refreshes; the others keep using the old value meanwhile,
        # so an expiry does not take a database connection per request.
        _settings_cache = (cached[0], now)
    try:
        from backend.app.db.session import get_async_db_context

        async with get_async_db_context() as db:
            settings = await load_rpm_settings(db)
    except Exception as exc:
        # Keep the last known limits: a database hiccup must not lift them.
        logger.warning("rpm_settings_unreadable", error=str(exc))
        # Never read yet: use the built-in default, and try again next time.
        return cached[0] if cached is not None else RpmSettings()
    except BaseException:
        _settings_cache = cached  # the client left: the next request refreshes
        raise
    _settings_cache = (settings, now)
    return settings


def reset_rpm_settings_cache() -> None:
    """Apply a change at once in this worker (others within 30 seconds)."""
    global _settings_cache
    if _settings_cache is not None:
        # Expired, not forgotten: see get_rpm_settings on an unreadable database.
        _settings_cache = (_settings_cache[0], float("-inf"))


# --------------------------------------------------------------------------
# Enforcement
# --------------------------------------------------------------------------


def real_model_name(model: str) -> str:
    """The model an alias points to. Enforcement expects this name. Endpoints
    that route by it resolve it themselves; this is for those that do not.
    Resolve once: an alias may share its name with a real model."""
    from backend.app.core.telemetry.registry import get_registry

    return get_registry().resolve_alias(model)[0]


async def _enforce(rule: RpmRule) -> None:
    if rule.limit <= NO_LIMIT:
        return
    from backend.app.core.redis_client import check_rpm

    allowed, current = await check_rpm(rule.bucket, rule.limit)
    if not allowed:
        # Clients read the number out of this sentence (docs: VandalChat), so
        # anything new goes after it.
        detail = f"Rate limit exceeded: {rule.limit} requests per minute (current: {current})"
        if rule.source == SOURCE_MODEL:
            detail += f". This limit applies to the model '{rule.model}'."
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)


async def enforce_rpm(
    user: Any, quota: Optional[Any], api_key: Optional[Any], model: Optional[str] = None
) -> None:
    """Count this request and raise 429 when it is over the limit. Pass the
    model (its real name, not an alias) whenever the request has one."""
    await _enforce(resolve_rpm(user, quota, api_key, model, await get_rpm_settings()))


async def enforce_model_rpm(user: Any, api_key: Optional[Any], model: str, *, counted: bool = False) -> None:
    """Enforce a model's own limit where the general one does not apply: jobs
    (video, 3D, a scanned PDF in chat), which other limits pace, and a request
    that moves to another model after it was ``counted``. A limit on the API
    key still comes first, and is not charged twice."""
    rule = resolve_rpm(user, None, api_key, model, await get_rpm_settings())
    if rule.source == SOURCE_MODEL or (rule.source == SOURCE_KEY and not counted):
        await _enforce(rule)
