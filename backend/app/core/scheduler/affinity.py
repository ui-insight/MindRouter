############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# affinity.py: Conversation affinity for backend routing
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Conversation affinity: send a conversation's next turn to the backend that
served its previous turn, where that backend's prefix cache still holds it.

Why: when several backends serve a model, routing scores them on load alone,
so an agent's turns alternate between backends. A backend keeps the prompt it
just processed in its prefix cache; a turn that lands on another backend
reprocesses the whole conversation, and while it does, every other request on
that backend waits. Measured 2026-12-05 on gemma-4-31b (two backends,
130k-230k-token agent sessions): turns that switched backend took a median
131 s, turns that stayed 19.5 s.

How it works:

- Fingerprint: a keyed hash after each message, each one chained on the one
  before (hash i covers messages 1..i), seeded with the API key id and the
  model. Messages are taken in the order the backend sees them: the vLLM and
  Ollama translators move system messages to the front, so a system message
  appended at the end (the Responses API web-search nudge) does not break
  the match between turns. Identical prompts from two API keys never share
  routing, and nothing reversible is stored.
- Remember: after routing, hash of the whole request -> backend id in Redis
  (shared by every worker, time-bucketed hashes, 20 to 30 minutes); this
  worker's own memory when Redis is unavailable. Also when only one backend
  could take the request (the other down or restarting), so a conversation
  does not later return to a backend that missed its newer turns.
- Look up: an agent's next request is the previous one plus the reply and the
  tool results, so one MGET of its hashes, longest first, finds the previous
  turn's backend. An edited or branched conversation finds its longest shared
  start.
- Prefer: when that backend passed the hard constraints and has at most
  ``max_skew`` more requests in flight than the least busy eligible backend,
  it goes first. Otherwise ordinary scoring decides, and the new backend is
  remembered.
- Scope: chat requests estimated at ``min_prompt_tokens`` or more, for a model
  with two or more backends. Fair-share ordering is unchanged: this only
  chooses among backends. Off unless the admin turns on ``scheduler.affinity``
  (Admin -> Settings -> Conversation Affinity).
"""

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.app.core import redis_client
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

# app_config key and its bounds (the Settings form validates against these).
CONFIG_KEY = "scheduler.affinity"
DEFAULT_MIN_PROMPT_TOKENS = 8000
DEFAULT_MAX_SKEW = 4
MIN_PROMPT_TOKENS_FLOOR = 1024
MIN_PROMPT_TOKENS_CEILING = 10_000_000
MAX_SKEW_CEILING = 1000

# A backend's prefix cache rarely keeps an idle conversation longer than this.
TTL_SECONDS = 1200
# Boundaries kept per request (the newest ones; the last is the whole request).
MAX_BOUNDARIES = 256

_CONFIG_TTL_S = 30.0
_LOCAL_MAX_ENTRIES = 20_000

# Outcomes, logged on job_routed as ``affinity``.
HIT = "hit"                  # remembered backend chosen
BUSY = "busy"                # remembered backend too busy: ordinary scoring
UNAVAILABLE = "unavailable"  # remembered backend excluded, down or full
MISS = "miss"                # nothing remembered for this conversation


@dataclass(frozen=True)
class AffinityConfig:
    enabled: bool = False
    min_prompt_tokens: int = DEFAULT_MIN_PROMPT_TOKENS
    max_skew: int = DEFAULT_MAX_SKEW

    def as_dict(self) -> Dict[str, Any]:
        return {"enabled": self.enabled, "min_prompt_tokens": self.min_prompt_tokens, "max_skew": self.max_skew}


def parse_config(raw: Any) -> AffinityConfig:
    """The stored setting as a config. Anything malformed falls back to the
    default for that field, and only a literal ``true`` turns it on."""
    if not isinstance(raw, dict):
        return AffinityConfig()

    def _int(name: str, default: int, lo: int, hi: int) -> int:
        value = raw.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int):
            return default
        return min(max(value, lo), hi)

    return AffinityConfig(
        enabled=raw.get("enabled") is True,
        min_prompt_tokens=_int("min_prompt_tokens", DEFAULT_MIN_PROMPT_TOKENS,
                               MIN_PROMPT_TOKENS_FLOOR, MIN_PROMPT_TOKENS_CEILING),
        max_skew=_int("max_skew", DEFAULT_MAX_SKEW, 0, MAX_SKEW_CEILING),
    )


_config_cache: Optional[Tuple[AffinityConfig, float]] = None
# One refresh at a time: when the cache expires under load, every routing
# call would otherwise open its own database session for the same read.
_config_lock = asyncio.Lock()


def _fresh_config() -> Optional[AffinityConfig]:
    cached = _config_cache
    if cached is not None and time.monotonic() - cached[1] < _CONFIG_TTL_S:
        return cached[0]
    return None


async def get_config() -> AffinityConfig:
    """``scheduler.affinity`` with a 30 s cache; unreadable means off."""
    global _config_cache
    config = _fresh_config()
    if config is not None:
        return config
    async with _config_lock:
        config = _fresh_config()  # another caller refreshed it while we waited
        if config is not None:
            return config
        config = AffinityConfig()
        try:
            from backend.app.db import crud
            from backend.app.db.session import get_async_db_context
            async with get_async_db_context() as db:
                config = parse_config(await crud.get_config_json(db, CONFIG_KEY, None))
        except Exception as exc:  # config unreadable: routing as before
            logger.warning("affinity_config_unreadable", error=str(exc))
        _config_cache = (config, time.monotonic())
        return config


def reset_config_cache() -> None:
    """Forget the cached setting (the admin handler calls this after a change,
    so this worker applies it at once; others within 30 s)."""
    global _config_cache
    _config_cache = None


# ---------------------------------------------------------------------------
# Fingerprint
# ---------------------------------------------------------------------------

def _hash_key() -> bytes:
    """Per-installation key, so a hash cannot be checked against a guessed prompt."""
    secret = get_settings().secret_key or ""
    return hashlib.sha256(b"mindrouter-conversation-affinity\x00" + secret.encode()).digest()


def _message_bytes(message: Any) -> bytes:
    data = message.model_dump(mode="json", exclude_none=True) if hasattr(message, "model_dump") else message
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()


def _is_system(message: Any) -> bool:
    role = message.get("role") if isinstance(message, dict) else getattr(message, "role", None)
    return getattr(role, "value", role) == "system"


def backend_order(messages: Sequence[Any]) -> List[Any]:
    """System messages first, the rest in order: what the vLLM and Ollama
    translators send, so the hashes follow the backend's actual prompt."""
    return [m for m in messages if _is_system(m)] + [m for m in messages if not _is_system(m)]


def prefix_hashes(api_key_id: int, model: str, messages: Sequence[Any], key: Optional[bytes] = None) -> List[str]:
    """Keyed hash after each message (in backend order); element i covers
    the first i+1 messages.

    Covers everything the message carries (text, images, tool calls and
    results, resent reasoning), so two requests share a hash only when their
    conversations are identical up to that point. Returns the newest
    MAX_BOUNDARIES; the last element covers the whole request.
    """
    key = key or _hash_key()
    chain = hashlib.blake2b(f"{api_key_id}\x00{model}".encode(), key=key, digest_size=16).digest()
    out: List[str] = []
    for message in backend_order(messages):
        digest = hashlib.blake2b(_message_bytes(message), digest_size=32).digest()
        chain = hashlib.blake2b(chain + digest, key=key, digest_size=16).digest()
        out.append(chain.hex())
    return out[-MAX_BOUNDARIES:]


async def hashes_for(job: Any) -> List[str]:
    """The job's hashes, computed once and off the event loop (a long agent
    conversation is megabytes of JSON)."""
    hashes = getattr(job, "prefix_hashes", None)
    if hashes is None:
        hasher = getattr(job, "prefix_hasher", None)
        if hasher is None:
            return []
        hashes = await asyncio.to_thread(hasher)
        job.prefix_hashes = hashes
        job.prefix_hasher = None  # drop the reference to the messages
    return hashes


# ---------------------------------------------------------------------------
# Memory: Redis, with this worker's own copy as the fallback
# ---------------------------------------------------------------------------

class _LocalMemory:
    """Bounded LRU with expiry, used when Redis is unavailable."""

    def __init__(self, max_entries: int = _LOCAL_MAX_ENTRIES):
        self._max = max_entries
        self._data: "OrderedDict[str, Tuple[int, float]]" = OrderedDict()

    def get(self, h: str) -> Optional[int]:
        item = self._data.get(h)
        if item is None:
            return None
        backend_id, expires = item
        if time.monotonic() >= expires:
            self._data.pop(h, None)
            return None
        self._data.move_to_end(h)
        return backend_id

    def set(self, h: str, backend_id: int, ttl_seconds: int) -> None:
        self._data[h] = (backend_id, time.monotonic() + ttl_seconds)
        self._data.move_to_end(h)
        while len(self._data) > self._max:
            self._data.popitem(last=False)

    def clear(self) -> None:
        self._data.clear()


_local = _LocalMemory()


async def lookup(hashes: Sequence[str]) -> Optional[int]:
    """Backend that served the longest earlier part of this conversation."""
    if not hashes:
        return None
    newest_first = list(reversed(hashes))
    values = await redis_client.get_affinity(newest_first)
    for value in values or []:
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    # Redis unavailable, or it missed something only this worker wrote
    # while Redis was down.
    for h in newest_first:
        backend_id = _local.get(h)
        if backend_id is not None:
            return backend_id
    return None


async def remember(full_hash: str, backend_id: int) -> None:
    _local.set(full_hash, backend_id, TTL_SECONDS)
    await redis_client.set_affinity(full_hash, backend_id)


# ---------------------------------------------------------------------------
# Preference
# ---------------------------------------------------------------------------

def prefer(scores: List[Any], remembered_id: Optional[int], queue_depths: Dict[int, int],
           max_skew: int) -> Tuple[List[Any], str]:
    """Move the remembered backend to the front when it is eligible and has at
    most ``max_skew`` more requests in flight than the least busy eligible one."""
    if remembered_id is None:
        return scores, MISS
    eligible = [s for s in scores if s.total_score >= 0]
    target = next((s for s in eligible if s.backend_id == remembered_id), None)
    if target is None:
        return scores, UNAVAILABLE
    least = min(queue_depths.get(s.backend_id, 0) for s in eligible)
    if queue_depths.get(remembered_id, 0) - least > max_skew:
        return scores, BUSY
    return [target] + [s for s in scores if s is not target], HIT
