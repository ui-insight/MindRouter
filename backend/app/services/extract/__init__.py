############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/extract/__init__.py: typed extraction ("System One:
# Extract") — Cloudflare Clairic behind MindRouter.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Typed extraction: a state and a schema of typed fields in, typed values out.

The HTTP surface is Cloudflare's Clairic request and response ("System One:
Extract"); see ``wire.py`` for the request and ``upstream.py`` for the server
that answers it (``clairic_service`` on a GPU node). The route lives in
``api/extract_api.py`` and mirrors ``/v1/systemone``.

Config
------
All knobs live in ``app_config`` under ``extract.*`` (see
``get_extract_config``) and on the Admin -> Settings card; no environment
variable. The capability is OFF unless ``extract.enabled``.
"""
from __future__ import annotations

DEFAULT_MODEL = "clairic"
# Names a caller may send for "this server's default extraction model".
LATEST_ALIASES = ("extract-latest",)
# Workers AI names (``@cf/cloudflare/clairic``) are accepted: the prefix is dropped.
CF_PREFIX = "@cf/cloudflare/"
# Clairic's serving aliases, mapped to the configured name they belong to.
NAME_ALIASES = {"clairic-27b": "clairic"}

# Hard caps; the settings may only lower them.
MAX_STATE_CHARS = 262_144          # about Clairic's 65k-token input
MAX_FIELDS = 256
DEFAULT_MAX_FIELDS = 64


class ExtractBackendError(Exception):
    """Raised by the upstream client; ``status_code`` is what the API should answer."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


async def _load_settings(db) -> dict:
    """Every ``extract.*`` row in one query (this runs on each request)."""
    import json

    from sqlalchemy import select

    from backend.app.db.models import AppConfig

    rows = await db.execute(select(AppConfig.key, AppConfig.value).where(AppConfig.key.like("extract.%")))
    settings = {}
    for key, raw in rows.all():
        try:
            settings[key] = json.loads(raw)
        except (ValueError, TypeError):
            continue  # an unreadable row falls back to its default
    return settings


def _int_setting(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):      # OverflowError: a hand-edited Infinity
        return default
    return max(low, min(high, number))


async def get_extract_config(db) -> dict:
    """Admin-configurable knobs (``app_config`` keys ``extract.*``)."""
    raw = await _load_settings(db)

    def get(name: str, default):
        value = raw.get(f"extract.{name}")
        return default if value is None else value

    upstreams = _upstreams(get("upstreams", {}))
    cfg = {
        "enabled": bool(get("enabled", False)),
        "default_model": str(get("default_model", DEFAULT_MODEL)),
        # Model names served by an extraction server: name -> ExtractUpstream.
        "upstreams": upstreams,
        "max_state_chars": _int_setting(get("max_state_chars", MAX_STATE_CHARS), MAX_STATE_CHARS, 1, MAX_STATE_CHARS),
        "max_fields": _int_setting(get("max_fields", DEFAULT_MAX_FIELDS), DEFAULT_MAX_FIELDS, 1, MAX_FIELDS),
        # Requests one gateway worker sends to one extraction server at a time.
        "backend_concurrency": _int_setting(get("backend_concurrency", 4), 4, 1, 64),
        # Keep the runtime's diagnostic keys in answers (off: Cloudflare's documented shape).
        "diagnostics": bool(get("diagnostics", False)),
    }
    fallbacks, problems = parse_fallbacks(get("fallbacks", {}), upstreams)
    if problems:
        from backend.app.logging_config import get_logger

        get_logger(__name__).warning("extract_setting_invalid", setting="fallbacks", problems=problems)
    cfg["fallbacks"] = fallbacks
    return cfg


def parse_fallbacks(raw, known) -> tuple[dict, list]:
    """Validate ``extract.fallbacks``: ``{model: fallback model}``, both of them
    extraction models this server offers, one hop only. Returns (valid
    entries, problems); a bad entry is dropped, never guessed at."""
    if raw in (None, "", {}):
        return {}, []
    if not isinstance(raw, dict):
        return {}, ["fallbacks must be a JSON object of model name -> fallback model name"]
    known = set(known)
    out, problems = {}, []
    for name, target in raw.items():
        if not isinstance(name, str) or not isinstance(target, str):
            problems.append(f"{str(name)[:60]}: model names must be strings")
        elif name not in known:
            problems.append(f"{name[:60]}: not an extraction model on this server")
        elif target not in known:
            problems.append(f"{name[:60]}: fallback '{target[:60]}' is not an extraction model on this server")
        elif target == name:
            problems.append(f"{name[:60]}: a model cannot fall back to itself")
        else:
            out[name] = target
    return out, problems


def resolve_name(requested: str | None, cfg: dict) -> str:
    """The configured model name a request means."""
    if requested is None or requested in LATEST_ALIASES:
        return cfg["default_model"]
    name = requested[len(CF_PREFIX):] if requested.startswith(CF_PREFIX) else requested
    if name not in cfg["upstreams"] and NAME_ALIASES.get(name) in cfg["upstreams"]:
        name = NAME_ALIASES[name]
    return name


def _upstreams(raw) -> dict:
    from .upstream import parse_extract_upstreams

    upstreams, problems = parse_extract_upstreams(raw)
    if problems:
        # Saved through the admin form these are already valid; this only
        # fires for a hand-edited app_config row. Bad entries are skipped.
        from backend.app.logging_config import get_logger

        get_logger(__name__).warning("extract_upstreams_invalid", problems=problems)
    return upstreams


_backend = None


def get_extract_backend():
    """The client for extraction servers (one per process)."""
    global _backend
    if _backend is None:
        from .upstream import ExtractUpstreamBackend

        _backend = ExtractUpstreamBackend()
    return _backend


__all__ = [
    "CF_PREFIX",
    "DEFAULT_MODEL",
    "ExtractBackendError",
    "LATEST_ALIASES",
    "get_extract_backend",
    "get_extract_config",
    "parse_fallbacks",
    "resolve_name",
]
