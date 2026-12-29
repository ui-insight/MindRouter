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

"""How many requests per minute may this person send?

Two limits apply to every request, and it has to fit both.

The **aggregate limit** covers everything the person sends, to all models
together. First match wins:

1. the calling API key's own ``rpm_limit``, when it has one;
2. a limit set for this person (``quotas.rpm_limit_override``);
3. the person's group (``groups.rpm_limit``);
4. the MindRouter-wide default (Admin > Groups).

``0`` means "no limit" at levels 2-4, as it does for token budgets, and an
unset level falls through to the next.

A **model limit** (Admin > Models) covers what each person sends to that one
model. It comes on top of the aggregate limit, so it can only restrict: large
models get a low one, and a number above someone's aggregate limit changes
nothing for them.

A request is counted against both or, when either is full, against neither:
being refused by one model does not use up what is left for the others. The
429 says which limit was reached and what both are (core/limit_errors.py).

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

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from backend.app.core.limit_errors import LimitExceeded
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
    """The MindRouter-wide default aggregate limit and the model limits."""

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
    """One limit a request has to fit, and the count it goes into."""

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
                if limit > NO_LIMIT:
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


def aggregate_rpm(
    user: Any, quota: Optional[Any], settings: RpmSettings, api_key: Optional[Any] = None
) -> tuple[int, str]:
    """``(limit, source)`` for everything this person sends, all models
    together. The user's ``group`` relationship must be loaded."""
    key_limit = getattr(api_key, "rpm_limit", None) if api_key is not None else None
    if key_limit:
        return int(key_limit), SOURCE_KEY
    override = getattr(quota, "rpm_limit_override", None) if quota is not None else None
    if override is not None:
        return int(override), SOURCE_USER
    group = getattr(user, "group", None)
    group_limit = getattr(group, "rpm_limit", None) if group is not None else None
    if group_limit is not None:
        return int(group_limit), SOURCE_GROUP
    return settings.default, SOURCE_DEFAULT


def _model_rules(user: Any, model: Optional[str], settings: RpmSettings) -> list[RpmRule]:
    limit = settings.for_model(model)
    if limit is None:
        return []
    return [RpmRule(limit, SOURCE_MODEL, f"user:{user.id}:model:{model.casefold()}", model)]


def resolve_rpm(
    user: Any, quota: Optional[Any], api_key: Optional[Any], model: Optional[str], settings: RpmSettings
) -> list[RpmRule]:
    """The limits this request has to fit, the aggregate one first. ``model``
    is the real model name, not an alias."""
    limit, source = aggregate_rpm(user, quota, settings, api_key)
    aggregate = [RpmRule(limit, source, f"user:{user.id}")] if limit > NO_LIMIT else []
    return aggregate + _model_rules(user, model, settings)


# --------------------------------------------------------------------------
# Settings, cached per worker like the gateway's other request-path settings.
# --------------------------------------------------------------------------

_SETTINGS_TTL_S = 30.0
_SETTINGS_WAIT_S = 0.5
_settings_cache: Optional[tuple[RpmSettings, float]] = None  # and when it was read
_settings_changed_at = float("-inf")
_settings_lock = asyncio.Lock()


async def load_rpm_settings(db: Any) -> RpmSettings:
    """Read the settings now, for a page that shows or edits them."""
    from backend.app.db import crud

    return parse_settings(
        await crud.get_config_json(db, DEFAULT_RPM_KEY, None),
        await crud.get_config_json(db, MODEL_RPM_KEY, None),
    )


async def get_rpm_settings() -> RpmSettings:
    """The settings, at most 30 seconds old."""
    if (fresh := _fresh_settings()) is not None:
        return fresh
    # One request reads; those that arrive meanwhile wait for it instead of
    # going on with the old limits, which on an idle worker can be hours old.
    # Not for long: each of them holds a database connection, and the reader
    # needs one from the same pool.
    try:
        async with asyncio.timeout(_SETTINGS_WAIT_S):
            await _settings_lock.acquire()
    except TimeoutError:
        return _settings_cache[0] if _settings_cache is not None else RpmSettings()
    try:
        return _fresh_settings() or await _read_settings()
    finally:
        _settings_lock.release()


def _fresh_settings() -> Optional[RpmSettings]:
    if _settings_cache is None:
        return None
    settings, read_at = _settings_cache
    if read_at > _settings_changed_at and time.monotonic() - read_at < _SETTINGS_TTL_S:
        return settings
    return None


async def _read_settings() -> RpmSettings:
    global _settings_cache
    now = time.monotonic()
    try:
        from backend.app.db.session import get_async_db_context

        async with get_async_db_context() as db:
            settings = await load_rpm_settings(db)
    except Exception as exc:
        logger.warning("rpm_settings_unreadable", error=str(exc))
        if _settings_cache is None:
            # Never read yet: use the built-in default, and try again next time.
            return RpmSettings()
        # Keep the last known limits: a database hiccup must not lift them.
        settings = _settings_cache[0]
    _settings_cache = (settings, now)
    return settings


def reset_rpm_settings_cache() -> None:
    """Apply a change at once in this worker (others within 30 seconds). The
    old settings are kept for when the database cannot be read, and a read that
    is already under way does not count as fresh."""
    global _settings_changed_at
    _settings_changed_at = time.monotonic()


def model_limits_by_name(settings: RpmSettings) -> dict[str, int]:
    """The models' own limits under every name a caller can use, to show to
    people. An alias shares its model's count."""
    from backend.app.core.telemetry.registry import get_registry

    limits = dict(settings.models)
    for alias, target in get_registry().get_alias_cache().items():
        limit = settings.for_model(target)
        if limit is not None:
            limits[alias] = limit
        else:
            # A retired model's name, now an alias: its old limit is unused.
            limits.pop(alias, None)
    return limits


# --------------------------------------------------------------------------
# Enforcement
# --------------------------------------------------------------------------


def real_model_name(model: str) -> str:
    """The model an alias points to. Enforcement expects this name. Endpoints
    that route by it resolve it themselves; this is for those that do not.
    Resolve once: an alias may share its name with a real model."""
    from backend.app.core.telemetry.registry import get_registry

    return get_registry().resolve_alias(model)[0]


async def _enforce(user: Any, rules: list[RpmRule]) -> None:
    from backend.app.core.redis_client import check_rpm

    allowed, counts = await check_rpm([(rule.bucket, rule.limit) for rule in rules])
    if not allowed:
        raise _limit_exceeded(user, [(rule, count, wait) for rule, (count, wait) in zip(rules, counts)])


def _limit_exceeded(user: Any, state: list[tuple[RpmRule, int, int]]) -> LimitExceeded:
    full = [(rule, count, wait) for rule, count, wait in state if count >= rule.limit]
    # With both full, name the aggregate limit: backing off one model would not
    # be enough. The wait is until the request fits both.
    rule, count, _ = full[0]
    retry_after = max(1, *(wait for _, _, wait in full))

    limits: dict[str, Any] = {"aggregate": None, "model": None}
    for r, n, wait in state:
        entry = {"requests_per_minute": r.limit, "current": n, "resets_in_seconds": wait}
        if r.source == SOURCE_MODEL:
            limits["model"] = {"model": r.model, **entry}
        else:
            limits["aggregate"] = {**entry, "source": r.source}
            if r.source == SOURCE_GROUP:
                limits["aggregate"]["group"] = getattr(user.group, "name", None)

    # Clients read the number out of the first sentence (docs: VandalChat), so
    # anything new goes after it.
    if rule.source == SOURCE_MODEL:
        which = f"This limit applies to the model '{rule.model}'."
    else:
        which = f"This is your aggregate limit, which covers all models together ({_SET_BY[rule.source]})."
        if len(full) > 1:
            which += f" The limit for the model '{full[1][0].model}' is reached too."
    return LimitExceeded(
        f"Rate limit exceeded: {rule.limit} requests per minute (current: {count}). "
        f"{which} Try again in {retry_after} seconds.",
        {
            "exceeded": "model" if rule.source == SOURCE_MODEL else "aggregate",
            "model": rule.model,
            "retry_after_seconds": retry_after,
            "limits": limits,
        },
        retry_after,
    )


_SET_BY = {
    SOURCE_KEY: "set on your API key",
    SOURCE_USER: "set for your account",
    SOURCE_GROUP: "set by your group",
    SOURCE_DEFAULT: "the MindRouter default",
}


async def enforce_rpm(
    user: Any, quota: Optional[Any], api_key: Optional[Any], model: Optional[str] = None
) -> None:
    """Count this request, and raise 429 when it does not fit the person's
    aggregate limit or the model's. Pass the model (its real name, not an
    alias) whenever the request has one."""
    await _enforce(user, resolve_rpm(user, quota, api_key, model, await get_rpm_settings()))


async def enforce_model_rpm(user: Any, model: str) -> None:
    """Only the model's limit, for a request that was already counted and now
    moves to another model."""
    await _enforce(user, _model_rules(user, model, await get_rpm_settings()))
