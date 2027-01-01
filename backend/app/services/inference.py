############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# inference.py: Core inference service for request routing and proxying
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Inference service - handles request routing and backend proxying."""

import asyncio
import json
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, NamedTuple, Optional, Set, Tuple

import httpx
import tiktoken
from fastapi import HTTPException, Request, status
from opentelemetry import trace
from sqlalchemy.ext.asyncio import AsyncSession

_tracer = trace.get_tracer(__name__)

from backend.app.core import server_keys
from backend.app.core.redis_client import incr_inflight_tokens, decr_inflight_tokens
from backend.app.core.canonical_schemas import (
    CanonicalChatRequest,
    CanonicalChatResponse,
    CanonicalChoice,
    CanonicalEmbeddingRequest,
    CanonicalEmbeddingResponse,
    CanonicalImageRequest,
    CanonicalMessage,
    CanonicalRerankRequest,
    CanonicalScoreRequest,
    MessageRole,
    ResponseFormatType,
    UsageInfo,
)
from backend.app.core.scheduler.policy import get_scheduler
from backend.app.core.scheduler.queue import Job, JobModality
from backend.app.core.stream_coalesce import StreamCoalescer
from backend.app.core.text_stream import (
    BackendStreamError,
    Utf8StreamDecoder,
    end_last_line,
    incomplete_stream,
    raise_for_stream_error,
    whole_tool_calls,
)
from backend.app.core.telemetry.registry import get_registry
from backend.app.core.translators import DiffusionOutTranslator, OllamaOutTranslator, VLLMOutTranslator
from backend.app.core.translators.text_completion_out import chat_to_text_completion
from backend.app.core.translators.vllm_out import (
    reasoning_promotion_applies as _reasoning_promotion_applies,
)
from backend.app.core.quota_budget import effective_token_budget, token_quota_exceeded
from backend.app.core.rpm_limits import enforce_rpm
from backend.app.core.server_answers import MAX_COLUMN_INT, BadAnswer, text as one_line, whole_number
from backend.app.core.whole_characters import whole_characters
from backend.app.db import crud
from backend.app.db.models import ApiKey, Backend, BackendEngine, BackendStatus, Modality, User
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

# One encoder for every event of a stream: json.dumps would make one per call.
_compact_json = json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).encode


def _stream_event(chunk: Dict[str, Any]) -> bytes:
    """``chunk`` as one server-sent event."""
    return b"data: " + _compact_json(chunk).encode() + b"\n\n"


def _answer_json(response: httpx.Response) -> Any:
    """``response.json()`` without halves of characters. The bytes are decoded as
    json.loads does it, whatever charset the server names."""
    body = response.content
    return json.loads(whole_characters(body.decode(json.detect_encoding(body), "surrogatepass")))


# What routing answers when a configured model has no healthy backend: the
# status, wording and Retry-After of the API surfaces' availability check
# (api/model_availability.py, which services cannot import without pulling in
# every router; a test keeps them in step).  The body stays a plain detail
# string, as routing's errors always were: OCR, the dashboard and the
# streaming paths read it as text.
MODEL_UNAVAILABLE_MESSAGE = (
    "The model '{model}' is temporarily unavailable — no healthy "
    "backend is currently serving it. Please retry shortly."
)
MODEL_UNAVAILABLE_RETRY_AFTER_SECONDS = 30
class ModelUnavailableError(HTTPException):
    """Routing's 503 for a configured model with no healthy backend.

    A marker for the API surfaces that re-shape service errors (the
    Responses API labels it ``model_unavailable``): no other service error
    carries it, whatever its status or headers.
    """

    model_unavailable = True


# Backend states the health poller can turn HEALTHY without an admin.
# DISABLED and DRAINING are set by an admin and stay until one changes them.
_SELF_RECOVERING_STATUSES = frozenset(
    {BackendStatus.HEALTHY, BackendStatus.UNHEALTHY, BackendStatus.UNKNOWN}
)


# Module-level tiktoken encoder (lazy singleton)
_tiktoken_encoder = None


def _ensure_encoder():
    """Lazily initialize (and return) the module-level tiktoken encoder."""
    global _tiktoken_encoder
    if _tiktoken_encoder is None:
        try:
            _tiktoken_encoder = tiktoken.get_encoding(get_settings().default_tokenizer)
        except Exception:
            _tiktoken_encoder = tiktoken.get_encoding("cl100k_base")
    return _tiktoken_encoder


def _encoded_length(encoder, text: str) -> int:
    """Tokens in a text. By default tiktoken raises an error for a text that
    contains the name of a special token, such as ``<|endoftext|>``. It also
    raises one for a million spaces in a row, so a long text goes in pieces."""
    size = 100_000
    return sum(len(encoder.encode(text[i:i + size], disallowed_special=())) for i in range(0, len(text), size))


def _tools_text(request: "CanonicalChatRequest") -> str:
    """The tool definitions, with letters as the model reads them."""
    return json.dumps([t.model_dump() for t in request.tools or []], ensure_ascii=False)


def count_request_text_chars(request: "CanonicalChatRequest") -> int:
    """Sum the input text characters in a chat request.

    Used as a cheap admission-control size gate before the (potentially
    expensive) tokenizer round-trip on the /tokenize endpoints.
    """
    total = 0
    for msg in request.messages or []:
        content = msg.content
        if isinstance(content, str):
            total += len(content)
        elif isinstance(content, list):
            for block in content:
                text = getattr(block, "text", None)
                if text:
                    total += len(text)
        if msg.reasoning:  # an earlier turn's reasoning, when the client sent it back
            total += len(msg.reasoning)
        total += sum(map(len, msg.tool_call_texts()))
    if request.tools:
        total += len(_tools_text(request))
    return total


def _tiktoken_estimate_sync(request: "CanonicalChatRequest", encoder, max_chars: int) -> int:
    """CPU-bound tiktoken estimate (runs off the event loop via to_thread).

    Caps the total number of characters fed to the encoder at ``max_chars``
    so a pathologically large prompt cannot pin a worker in a synchronous
    encode. The cap only bounds the *counting* cost — the actual prompt sent
    to the model is untouched. Per-message overhead is always accounted for.
    """
    total = 0
    budget = max_chars

    def _encode_capped(text) -> int:
        nonlocal budget
        if not text or budget <= 0:
            return 0
        chunk = text[:budget]
        budget -= len(chunk)
        return _encoded_length(encoder, chunk)

    for msg in request.messages or []:
        content = msg.content
        if isinstance(content, str):
            total += _encode_capped(content)
        elif isinstance(content, list):
            for block in content:
                total += _encode_capped(getattr(block, "text", None))
        total += _encode_capped(msg.reasoning)
        for text in msg.tool_call_texts():
            total += _encode_capped(text)
        # Per-message overhead (role, separators)
        total += 4

    # Tool definitions contribute tokens too
    if request.tools:
        total += _encode_capped(_tools_text(request))

    return total


async def _tiktoken_estimate(request: "CanonicalChatRequest") -> int:
    """Estimate input tokens using tiktoken (fallback for Ollama / vLLM errors).

    The synchronous encode is offloaded to a thread so it never blocks the
    event loop, and the text fed to it is capped at
    ``settings.tokenize_max_input_chars``.
    """
    encoder = _ensure_encoder()
    # getattr fallback keeps this robust if the shared setting has not yet been
    # added (concurrent settings work); default matches the contract. Coerce to
    # a positive int so a missing/misconfigured (non-numeric) value falls back
    # to the safe default instead of crashing this hot path.
    max_chars = getattr(get_settings(), "tokenize_max_input_chars", 2_000_000)
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars <= 0:
        max_chars = 2_000_000
    return await asyncio.to_thread(_tiktoken_estimate_sync, request, encoder, max_chars)


# Hard cap on max_tokens to prevent any single response from being excessively large
_MAX_OUTPUT_TOKENS = 65536

# Texts in one request to Ollama's /api/embed. It opens a connection to its own model
# process for every text at once: one list of 3,000, or 16 of 1,000, were too many.
OLLAMA_EMBED_TEXTS = 100
# What its 400 says when it could not reach its own model process. Every other 400
# counts as the client's: held against the server, a few would switch it off for all.
_OLLAMA_EMBED_SERVER_FAULT = re.compile(
    r"127\.0\.0\.1:|no longer running|not responding|connection refused|no slots available|unexpected EOF")

# Buffer reserved for internal overhead (template tokens, special tokens, etc.)
_TOKEN_BUFFER = 1024


async def _estimate_input_tokens(request: "CanonicalChatRequest") -> int:
    """Tiktoken estimate, memoized on the request so retries don't re-encode."""
    est = getattr(request, "_est_input_tokens", None)
    if est is None:
        est = await _tiktoken_estimate(request)
        request._est_input_tokens = est
    return est


def _invalidate_token_memos(request: "CanonicalChatRequest") -> None:
    """Drop memoized token counts (after messages change or a recount is forced)."""
    request._est_input_tokens = None
    request._exact_input_tokens = None


def _is_context_length_error(detail: Any) -> bool:
    """Detect a vLLM 400 caused by context-window overflow."""
    text = detail if isinstance(detail, str) else json.dumps(detail, default=str)
    text = text.lower()
    return "context length" in text or "max_model_len" in text


# ollama.enforce_num_ctx is read on every Ollama attempt — cache the DB config
# value for a short TTL instead of opening a fresh session on the hot path.
_ENFORCE_NUM_CTX_TTL_S = 30.0
_enforce_num_ctx_cache: Optional[Tuple[bool, float]] = None


async def _get_enforce_num_ctx() -> bool:
    """Read the ollama.enforce_num_ctx config with a 30s TTL cache."""
    global _enforce_num_ctx_cache
    cached = _enforce_num_ctx_cache
    now = time.monotonic()
    if cached is not None and now - cached[1] < _ENFORCE_NUM_CTX_TTL_S:
        return cached[0]
    from backend.app.db.session import get_async_db_context
    async with get_async_db_context() as cfg_db:
        value = bool(await crud.get_config_json(cfg_db, "ollama.enforce_num_ctx", True))
    _enforce_num_ctx_cache = (value, now)
    return value


# reasoning.default_effort: the level sent when a client turns thinking on
# without choosing one, on a family that has levels. Cached like
# ollama.enforce_num_ctx; read only when a request actually needs it.
_DEFAULT_EFFORT_TTL_S = 30.0
_default_effort_cache: Optional[Tuple[Optional[str], float]] = None


async def _get_default_effort() -> Optional[str]:
    """Read reasoning.default_effort (a gateway level) with a 30s TTL cache."""
    global _default_effort_cache
    from backend.app.core.reasoning import FALLBACK_DEFAULT_EFFORT, normalize_level

    cached = _default_effort_cache
    now = time.monotonic()
    if cached is not None and now - cached[1] < _DEFAULT_EFFORT_TTL_S:
        return cached[0]
    value: Optional[str] = FALLBACK_DEFAULT_EFFORT
    try:
        from backend.app.db.session import get_async_db_context
        async with get_async_db_context() as cfg_db:
            raw = await crud.get_config_json(cfg_db, "reasoning.default_effort", FALLBACK_DEFAULT_EFFORT)
        value = normalize_level(raw) if raw else None
    except Exception as exc:  # config unreadable → the built-in fallback
        logger.warning("reasoning_default_effort_unreadable", error=str(exc))
    _default_effort_cache = (value, now)
    return value


# reasoning.forward_history (core/reasoning.py): whether earlier assistant
# reasoning reaches the backend when a model has no override of its own.
# Cached like reasoning.default_effort.
_FORWARD_HISTORY_TTL_S = 30.0
_forward_history_cache: Optional[Tuple[bool, float]] = None


def _model_row_for(models, name: str):
    """The backend's row for ``name``: exact match, else case-insensitive
    (the models table's utf8mb4_general_ci collation matches names that way
    when the backend's models are looked up), else the first row as before.
    Comparing case-sensitively here used to hand a case-variant name another
    model's row — its context length, reasoning profile and overrides."""
    for m in models:
        if m.name == name:
            return m
    folded = (name or "").casefold()
    for m in models:
        if (m.name or "").casefold() == folded:
            return m
    return models[0]


# Per-model reasoning_history_override values by (case-folded) model name,
# for the early pre-filter below; same 30 s TTL as the fleet setting.
_HISTORY_OVERRIDES_TTL_S = 30.0
_history_overrides_cache: Optional[Tuple[Dict[str, Set[bool]], float]] = None


async def _get_reasoning_history_overrides() -> Dict[str, Set[bool]]:
    """{model name casefolded: set of non-null overrides across its rows}."""
    global _history_overrides_cache
    cached = _history_overrides_cache
    now = time.monotonic()
    if cached is not None and now - cached[1] < _HISTORY_OVERRIDES_TTL_S:
        return cached[0]
    value: Dict[str, Set[bool]] = {}
    try:
        from sqlalchemy import select

        from backend.app.db.models import Model
        from backend.app.db.session import get_async_db_context
        async with get_async_db_context() as cfg_db:
            rows = await cfg_db.execute(
                select(Model.name, Model.reasoning_history_override)
                .where(Model.reasoning_history_override.isnot(None))
            )
            for name, override in rows.all():
                value.setdefault((name or "").casefold(), set()).add(bool(override))
    except Exception as exc:  # unreadable → no overrides; the fleet setting decides
        logger.warning("reasoning_history_overrides_unreadable", error=str(exc))
    _history_overrides_cache = (value, now)
    return value


def reset_reasoning_history_caches() -> None:
    """Forget the cached fleet setting and per-model overrides (called by the
    admin handlers after a change, so this worker applies it at once)."""
    global _forward_history_cache, _history_overrides_cache
    _forward_history_cache = None
    _history_overrides_cache = None


async def prefilter_reasoning_history(request) -> None:
    """Drop earlier reasoning up front when no backend could be sent it.

    The inbound translators keep every earlier turn's reasoning; the real
    keep/strip decision is per attempt (apply_reasoning_history_policy). But
    the audit record and the DLP scan happen BEFORE routing, so without this
    they would store and scan reasoning that will never be forwarded — with
    the feature off, every agent session's audit rows would repeat all
    earlier reasoning (growing with the square of the turn count), DLP would
    alert on model-written text, and old reasoning would push the newest
    message out of DLP's scan window. Keeps it only if the requested model
    (alias resolved) has a row that forwards, or has no override and the
    fleet setting forwards.
    """
    messages = getattr(request, "messages", None)
    if not messages or not any(getattr(m, "reasoning", None) for m in messages):
        return
    name = str(getattr(request, "model", "") or "")
    try:
        resolved, _ = get_registry().resolve_alias(name)
    except Exception:
        resolved = name
    overrides = await _get_reasoning_history_overrides()
    values = overrides.get(str(resolved).casefold()) or overrides.get(name.casefold())
    may_forward = (True in values) if values else await _get_forward_history_default()
    if may_forward:
        return
    for m in messages:
        if m.reasoning:
            m.reasoning = None
    _invalidate_token_memos(request)
    logger.debug("reasoning_history_prefiltered", model=name)


async def _get_forward_history_default() -> bool:
    """Read reasoning.forward_history (a bool) with a 30s TTL cache."""
    global _forward_history_cache
    from backend.app.core.reasoning import FORWARD_HISTORY_DEFAULT, FORWARD_HISTORY_KEY

    cached = _forward_history_cache
    now = time.monotonic()
    if cached is not None and now - cached[1] < _FORWARD_HISTORY_TTL_S:
        return cached[0]
    value = FORWARD_HISTORY_DEFAULT
    try:
        from backend.app.db.session import get_async_db_context
        async with get_async_db_context() as cfg_db:
            value = bool(await crud.get_config_json(cfg_db, FORWARD_HISTORY_KEY, FORWARD_HISTORY_DEFAULT))
    except Exception as exc:  # config unreadable → the built-in default (off)
        logger.warning("reasoning_forward_history_unreadable", error=str(exc))
    _forward_history_cache = (value, now)
    return value


async def apply_reasoning_history_policy(request, model_name: str, model_row) -> None:
    """Keep or drop earlier assistant reasoning for the model this attempt hits.

    The inbound translators keep every earlier turn's reasoning the client
    sent back; this decides whether the backend sees it: the model's
    ``reasoning_history_override`` if set, else ``reasoning.forward_history``.
    Reasoning is only ever forwarded on assistant messages. Runs per attempt
    BEFORE max_tokens is capped, so the token count matches what is sent;
    a failover attempt targets the same model name, so it decides the same.
    """
    messages = getattr(request, "messages", None)
    if not messages or not any(m.reasoning for m in messages):
        return
    from backend.app.core.reasoning import forward_history_for

    override = getattr(model_row, "reasoning_history_override", None)
    fleet_default = await _get_forward_history_default() if override is None else False
    keep = forward_history_for(override, fleet_default)
    stripped = 0
    for m in messages:
        if m.reasoning and (not keep or m.role != MessageRole.ASSISTANT):
            m.reasoning = None
            stripped += 1
    if stripped:
        _invalidate_token_memos(request)
    logger.debug(
        "reasoning_history", model=model_name, forwarded=keep,
        override=override, stripped_messages=stripped,
    )


# Per-model sampling floor / token cap (core/sampling_policy.py), read from
# app_config "sampling.policies" with the same 30 s TTL cache as the default
# reasoning level. Empty by default: the admin opts models in.
_SAMPLING_POLICY_TTL_S = 30.0
_sampling_policy_cache: Optional[Tuple[dict, float]] = None


async def _get_sampling_policies() -> dict:
    """Read sampling.policies (model → SamplingPolicy) with a 30s TTL cache."""
    global _sampling_policy_cache
    from backend.app.core.sampling_policy import CONFIG_KEY, parse_policies
    cached = _sampling_policy_cache
    now = time.monotonic()
    if cached is not None and now - cached[1] < _SAMPLING_POLICY_TTL_S:
        return cached[0]
    policies: dict = {}
    try:
        from backend.app.db.session import get_async_db_context
        async with get_async_db_context() as cfg_db:
            raw = await crud.get_config_json(cfg_db, CONFIG_KEY, None)
        policies = parse_policies(raw)
    except Exception as exc:  # config unreadable → no clamping this time
        logger.warning("sampling_policies_unreadable", error=str(exc))
    _sampling_policy_cache = (policies, now)
    return policies


async def get_sampling_policy(model_name: Optional[str]):
    """The admin sampling policy that applies to a (resolved) model, or None."""
    from backend.app.core.sampling_policy import policy_for
    policies = await _get_sampling_policies()
    return policy_for(policies, model_name) if policies else None


async def apply_sampling_policy(request, model_name: str) -> None:
    """Apply the model's admin sampling policy, if any: fill the temperature /
    top_p defaults the client left out, then clamp temperature / max_tokens.

    Runs right after apply_reasoning_policy on every attempt, so it covers
    chat, completions, Responses and Anthropic requests alike. A retry goes to
    another replica of the same model, so values filled on the first attempt
    stay right. Logged, never rejected: the client gets its answer at the
    clamped values.
    """
    from backend.app.core.sampling_policy import apply_policy, fill_defaults
    policy = await get_sampling_policy(model_name)
    if policy is None:
        return
    filled = fill_defaults(request, policy)
    if filled:
        # Routine (every request that omits them): debug, not info.
        logger.debug("sampling_defaults_applied", model=model_name, **filled)
    changes = apply_policy(request, policy)
    if changes:
        logger.info(
            "sampling_policy_applied", model=model_name,
            **{k: {"from": v[0], "to": v[1]} for k, v in changes.items()},
        )


async def apply_reasoning_policy(request, model_name: str, model_row, settings) -> None:
    """Resolve the request's think/reasoning_effort for the model it will hit.

    Runs once per attempt, after routing, on both the streaming and the
    non-streaming path.  Implements the gateway rules in core/reasoning.py:
    any explicit level is an opt-in, `think: false` wins, nothing said means
    off on a model with a switch (THINKING_OFF_BY_DEFAULT), and a level is
    translated to the family's own name or dropped when the family has none.
    After this the request carries the backend-facing values only.
    """
    if not hasattr(request, "think"):
        return
    from backend.app.core.reasoning import (
        InvalidReasoningLevel, profile_for, resolve_reasoning,
    )

    profile = profile_for(
        model_name,
        family=getattr(model_row, "family", None),
        supports_thinking=getattr(model_row, "supports_thinking", None),
    )
    think = request.think
    effort = getattr(request, "reasoning_effort", None)
    default_effort = None
    if profile.has_levels and effort is None and (think is True or isinstance(think, str)):
        default_effort = await _get_default_effort()
    try:
        resolved = resolve_reasoning(
            think, effort, profile,
            off_by_default=bool(getattr(settings, "thinking_off_by_default", True)),
            default_effort=default_effort,
        )
    except InvalidReasoningLevel as exc:
        # Admin config (chat.think) is the only path that bypasses the
        # canonical validator; treat a bad stored value as "unspecified".
        logger.warning("reasoning_level_invalid", model=model_name, error=str(exc))
        resolved = resolve_reasoning(
            think if isinstance(think, bool) else None, None, profile,
            off_by_default=bool(getattr(settings, "thinking_off_by_default", True)),
            default_effort=None,
        )
    request.think = resolved.enabled
    if hasattr(request, "reasoning_effort"):
        request.reasoning_effort = resolved.effort
    if resolved.ignored_effort:
        logger.info(
            "reasoning_level_ignored", model=model_name, family=profile.family,
            level=resolved.ignored_effort,
        )


class _RequestIds(NamedTuple):
    """Scalar identity of a request audit row, for writes detached from the request.

    The streaming generators capture this synchronously right after
    _create_request_record commits, and the post-[DONE] completion write and
    the streaming failure write use ONLY these scalars. Those writes run in
    shielded tasks that outlive the generator when the client disconnects,
    while FastAPI's get_async_db teardown commits / rolls back / closes the
    request-scoped session — a rollback expires the ORM instance, and two
    coroutines on the session's single aiomysql connection raise
    "readexactly() called while another coroutine is already waiting"
    (MySQL 2013/2014, lost accounting). So each detached attempt opens its own
    isolated session (_isolated_db_session) and never touches self.db or the
    ORM db_request.

    LOCK INVARIANT: the isolated session UPDATEs the requests, quotas and
    api_keys rows. That is only safe because self.db holds no row lock and no
    uncommitted write by then: _create_request_record commits every pre-stream
    write (quota reset, the request INSERT, and anything a dialect wrapper
    wrote on the shared session — e.g. the Responses web-search executor
    between rounds), and after that commit the streaming path runs only
    non-locking reads on self.db (crud.get_user_quota in _route_request_inner,
    a plain SELECT under InnoDB REPEATABLE READ). A write or a locking read
    (with_for_update) on self.db anywhere between that commit and the detached
    write would make EVERY stream wait out innodb_lock_wait_timeout against
    itself. _proxy_stream_with_retry also ends that read transaction after
    every routing attempt (_release_request_session), so self.db holds no
    pooled connection while streaming or while a detached write waits for its
    own. Guarded structurally by test_streaming_session_isolation.py
    (TestLockInvariant).
    """

    id: int
    user_id: int
    api_key_id: int

    @classmethod
    def of(cls, db_request) -> "_RequestIds":
        return cls(db_request.id, db_request.user_id, db_request.api_key_id)


def _ollama_usage(answer: Dict[str, Any]) -> UsageInfo:
    """The token counts the server put into an /api/chat answer, or into the
    last line of a streamed one.

    Only what the server counted is recorded, never an estimate. Ollama leaves
    a count out when it is 0, and both when it only loaded or unloaded the model.
    Any other answer without a count is recorded with 0 tokens too, and logged.
    """
    prompt, completion = (
        whole_number(answer.get(key), 0, MAX_COLUMN_INT // 2) or 0  # their sum has a column too
        for key in ("prompt_eval_count", "eval_count")
    )
    if not prompt and not completion and answer.get("done_reason") not in ("load", "unload"):
        logger.warning("ollama_answer_without_token_counts", model=answer.get("model"))
    return UsageInfo(prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt + completion)


def _error_message(detail: Any) -> str:
    """The text of an HTTPException's detail for the last event of a stream.

    The detail can be a model server's error body: the message in it, then.
    """
    error = detail.get("error") if isinstance(detail, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    return message if message and isinstance(message, str) else str(detail)


async def _scan_unfinished(request_ids: _RequestIds, error: HTTPException) -> None:
    """Queue the DLP scan of a request whose answer the model server broke off.

    It is recorded as failed, but its text was processed and part of the answer
    was delivered, so it is scanned like a completed one. Never fails.
    """
    if not isinstance(error.__cause__, BackendStreamError):
        return
    try:
        from backend.app.services.dlp_worker import enqueue_for_dlp

        await enqueue_for_dlp(request_ids.id)
    except Exception:
        pass


def _record_key_use(api_key_id) -> None:
    """Count one use of the key; services/key_usage.py writes it later.

    Never fails the request: a lost count is a display field, not accounting.
    """
    try:
        from backend.app.services import key_usage

        key_usage.record(api_key_id)
    except Exception:
        logger.warning("key_usage_record_failed", api_key_id=api_key_id)


def _isolated_db_session():
    """Open a short-lived, independent write session.

    Lazy-import wrapper around db.session.isolated_async_session (same pattern
    as _get_enforce_num_ctx, keeping the engine chain out of module import).
    The caller commits explicitly; rollback-on-error and the shielded close
    are handled by the context manager.
    """
    from backend.app.db.session import isolated_async_session

    return isolated_async_session()


async def limit_stream_silence(
    byte_iter: AsyncIterator[bytes],
    first_byte_timeout: float,
    idle_timeout: float,
    http_request: Optional[httpx.Request] = None,
) -> AsyncIterator[bytes]:
    """Pass a backend's byte stream through, raising ``httpx.ReadTimeout`` if
    it stays silent too long: ``first_byte_timeout`` before anything has
    arrived, ``idle_timeout`` between chunks after that.

    Only the wait for the backend is timed. Time the consumer spends between
    chunks (a slow client) does not count, and a cancellation from outside
    (the client went away) passes through untouched.
    """
    iterator = byte_iter.__aiter__()
    limit, started = first_byte_timeout, False
    while True:
        try:
            async with asyncio.timeout(limit):
                chunk = await iterator.__anext__()
        except StopAsyncIteration:
            return
        except TimeoutError:
            where = "mid-stream (stream idle limit)" if started else "before its first byte"
            raise httpx.ReadTimeout(
                f"backend sent nothing for {limit:.0f}s {where}", request=http_request
            ) from None
        yield chunk
        limit, started = idle_timeout, True


class InferenceService:
    """
    Handles inference request processing.

    Responsibilities:
    - Create and submit jobs to scheduler
    - Route requests to backends
    - Proxy requests and stream responses
    - Record audit logs
    - Track token usage
    """

    def __init__(self, db: AsyncSession):
        self.db = db
        self._settings = get_settings()
        self._scheduler = get_scheduler()
        self._registry = get_registry()
        self._latency_tracker = self._registry.latency_tracker
        self._http_client: Optional[httpx.AsyncClient] = None
        # Prompt redactions decided by the inline DLP gate, applied to the
        # outbound request by _create_request_record after the ORIGINAL is
        # stored (so the audit trail + async alert path see the real text).
        self._pending_prompt_redactions: list = []
        # Matting settings for a `background: "transparent"` image request,
        # read by _proxy_image_request and used by _apply_image_background.
        self._matting_config = None

    async def _get_http_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client with per-attempt timeout."""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = server_keys.client(
                timeout=httpx.Timeout(
                    connect=10.0,
                    read=float(self._settings.backend_request_timeout_per_attempt),
                    write=10.0,
                    pool=10.0,
                ),
                limits=httpx.Limits(
                    max_connections=200,
                    max_keepalive_connections=40,
                    keepalive_expiry=30,
                ),
            )
        return self._http_client

    def _make_inference_client(self, read_timeout: Optional[float] = None) -> httpx.AsyncClient:
        """Create a dedicated HTTP client for a single inference request.

        Unlike the shared pool client, this client is meant to be closed
        when the request completes or times out.  Closing it tears down
        the underlying TCP connection, which signals vLLM to abort any
        in-progress generation — preventing orphaned requests from
        occupying backend slots after MindRouter gives up.

        ``read_timeout`` overrides the per-attempt read timeout; streaming
        passes a longer one and enforces its own silence limits
        (see ``_backend_stream``).
        """
        if read_timeout is None:
            read_timeout = float(self._settings.backend_request_timeout_per_attempt)
        return server_keys.client(
            timeout=httpx.Timeout(
                connect=10.0,
                read=read_timeout,
                write=10.0,
                pool=10.0,
            ),
            limits=httpx.Limits(
                max_connections=1,
                max_keepalive_connections=0,
            ),
        )

    async def _close_inference_client(
        self,
        client: httpx.AsyncClient,
        backend: Backend,
        request_id: str,
    ) -> None:
        """Close a per-request inference client, aborting any in-flight work.

        Tearing down the TCP connection signals vLLM to abort generation,
        freeing the execution slot.
        """
        try:
            await client.aclose()
            logger.info(
                "backend_request_aborted",
                backend_id=backend.id,
                request_id=request_id,
            )
        except Exception:
            pass

    async def _count_input_tokens(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
    ) -> Tuple[int, bool]:
        """Count input tokens for a request.

        For vLLM backends, calls the /tokenize endpoint which applies the full
        chat template (including tool-calling overhead). Falls back to tiktoken
        estimation on failure. For Ollama backends, uses tiktoken directly.

        Counts are memoized on the request object so retry attempts don't
        re-tokenize identical messages.

        Returns:
            (token_count, is_estimate) — is_estimate is False only when vLLM
            /tokenize returned an authoritative count.
        """
        if backend.engine == BackendEngine.VLLM:
            cached = getattr(request, "_exact_input_tokens", None)
            if cached is not None:
                return cached, False
            try:
                payload = VLLMOutTranslator.translate_chat_request(request)
                payload.pop("stream", None)
                payload.pop("max_tokens", None)
                client = await self._get_http_client()
                resp = await asyncio.wait_for(
                    client.post(f"{backend.url}/tokenize", json=payload),
                    timeout=10.0,
                )
                resp.raise_for_status()
                count = resp.json().get("count", 0)
                request._exact_input_tokens = count
                return count, False
            except Exception as e:
                logger.warning(
                    "tokenize_fallback",
                    backend_id=backend.id,
                    error=str(e),
                )
                # Fall through to tiktoken estimation

        return await _estimate_input_tokens(request), True

    async def cap_max_tokens(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
        context_length: int,
        force_exact: bool = False,
    ) -> None:
        """Cap max_tokens to fit within the model's context window.

        The backend /tokenize round-trip is skipped only when the
        conservative tiktoken bound (estimate * 1.3 + per-message overhead
        + buffer) proves the shortcut is exactly equivalent to exact
        counting: an explicit max_tokens that provably fits, or an unset
        max_tokens whose room reaches the hard cap either way.  Otherwise —
        near the boundary, unset max_tokens without full-hard-cap room, or
        when exactness is required (auto_truncate, or force_exact after a
        context-length 400) — uses exact counting for vLLM (via /tokenize)
        or tiktoken estimation for Ollama, then applies:
            remaining = context_length - input_tokens - buffer
            max_tokens = min(requested, remaining, hard_cap)
        """
        if force_exact:
            # A context-length 400 slipped past the gate — recount from scratch.
            _invalidate_token_memos(request)
        elif not request.auto_truncate:
            est = await _estimate_input_tokens(request)
            bound = int(est * 1.3) + 16 * len(request.messages or []) + _TOKEN_BUFFER
            room = context_length - bound
            if request.max_tokens is not None:
                # Explicit budget: if even the conservative bound leaves room
                # for it, exact counting would return min(requested,
                # remaining) = requested — skipping /tokenize is provably
                # harmless.
                if room >= 2048 and room >= request.max_tokens:
                    request.max_tokens = min(request.max_tokens, _MAX_OUTPUT_TOKENS)
                    return
            elif room >= _MAX_OUTPUT_TOKENS:
                # Unset budget: the exact path would also cap at the hard
                # limit, so the shortcut yields an identical result.
                request.max_tokens = _MAX_OUTPUT_TOKENS
                return
            # Near the boundary, or unset max_tokens without full-hard-cap
            # room: fall through to exact counting so the default completion
            # budget stays context_length - exact_input - _TOKEN_BUFFER.

        input_tokens, is_estimate = await self._count_input_tokens(request, backend)

        remaining = context_length - input_tokens - _TOKEN_BUFFER
        reserve = min(request.max_tokens or 1024, 4096)

        def _estimator(text: str) -> int:
            return _encoded_length(_tiktoken_encoder, text)

        async def _estimated_budget() -> int:
            """A message-token budget for the trims, sized from the EXACT
            count: the trims measure messages with a tiktoken estimate that
            leaves out tool schemas, images and template overhead (10-25k
            tokens for an agent's tools), so a budget of "context minus
            reserve" would read as fitting and cut nothing. Cut the excess
            the exact count found instead."""
            from backend.app.core.context_trim import estimate_messages_tokens

            excess = input_tokens - (context_length - _TOKEN_BUFFER - reserve)
            est_total = await asyncio.to_thread(
                estimate_messages_tokens, request.messages, _estimator,
            )
            return est_total - excess

        if remaining <= 0 and any(m.reasoning for m in request.messages or []):
            # Forwarded reasoning (apply_reasoning_history_policy) is the
            # cheapest context to lose, on every client API: strip it, older
            # turns first. With truncation:"auto" the current tool loop's
            # reasoning is left for trim_messages_to_fit, which drops old
            # turns before touching it. Up to two passes, in case the
            # estimate under-counts reasoning relative to the backend.
            from backend.app.core.context_trim import strip_reasoning_to_fit

            _ensure_encoder()
            for _pass in range(2):
                before = request.messages
                budget = await _estimated_budget()
                request.messages = await asyncio.to_thread(
                    strip_reasoning_to_fit, before, budget, _estimator,
                    not request.auto_truncate,
                )
                if request.messages is before:
                    break
                _invalidate_token_memos(request)
                input_tokens, is_estimate = await self._count_input_tokens(
                    request, backend
                )
                remaining = context_length - input_tokens - _TOKEN_BUFFER
                logger.info(
                    "reasoning_stripped_to_fit",
                    input_tokens=input_tokens,
                    context_length=context_length,
                    model=request.model,
                )
                if remaining > 0:
                    break
        if remaining <= 0 and request.auto_truncate:
            # Responses API truncation:"auto" — drop oldest turns until
            # the input fits, reserving room for a useful response.
            from backend.app.core.context_trim import trim_messages_to_fit

            _ensure_encoder()  # ensure the module-level encoder is ready
            budget = await _estimated_budget()
            before = request.messages
            request.messages, dropped = await asyncio.to_thread(
                trim_messages_to_fit, request.messages, budget, _estimator,
            )
            # A new list means something changed: whole turns dropped, or
            # only earlier reasoning removed (dropped == 0).
            if request.messages is not before:
                _invalidate_token_memos(request)
                input_tokens, is_estimate = await self._count_input_tokens(
                    request, backend
                )
                remaining = context_length - input_tokens - _TOKEN_BUFFER
                logger.info(
                    "auto_truncate_applied",
                    dropped_messages=dropped,
                    input_tokens=input_tokens,
                    context_length=context_length,
                    model=request.model,
                )
        if remaining <= 0:
            logger.warning(
                "context_overflow",
                input_tokens=input_tokens,
                context_length=context_length,
                is_estimate=is_estimate,
                model=request.model,
            )
            # Allow a minimal output — the backend may still reject it,
            # but at least we give it a chance rather than failing here.
            remaining = 256

        requested = request.max_tokens if request.max_tokens is not None else _MAX_OUTPUT_TOKENS
        request.max_tokens = min(requested, remaining, _MAX_OUTPUT_TOKENS)

        logger.debug(
            "max_tokens_capped",
            input_tokens=input_tokens,
            is_estimate=is_estimate,
            context_length=context_length,
            requested=requested,
            capped=request.max_tokens,
        )

    @staticmethod
    def _dlp_scan_text(request: Any) -> Optional[str]:
        """Assemble the scannable prompt text from a canonical request.

        Uses the LIVE request (not stored audit content), so inline blocking
        works even when prompt capture is disabled.
        """
        from backend.app.services.dlp_scanner import extract_scannable_text

        messages = None
        raw = getattr(request, "messages", None)
        if raw:
            try:
                messages = [m.model_dump() if hasattr(m, "model_dump") else m for m in raw]
            except Exception:
                messages = None
        texts = []
        # `input` is the text of an embedding request. Both may be a list.
        for name in ("prompt", "input"):
            value = getattr(request, name, None)
            if value:
                texts += value if isinstance(value, list) else [value]
        # The bar keeps a pattern from matching across two separate texts, such
        # as the cells of a table.
        return extract_scannable_text(
            messages=messages, prompt="\n|\n".join(str(t) for t in texts) or None
        )

    async def enforce_prompt_dlp(
        self,
        request: Any,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        endpoint: str,
        extra_parameters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Inline DLP prompt gate — block and/or redact, per policy.

        Called by the API handlers BEFORE the stream/non-stream branch so a
        block returns a clean 4xx rather than a broken SSE stream. Returns
        immediately (no scan, no text extraction) unless an inline prompt action
        is active, so alert-only deployments keep zero added latency.

        Block: the request is recorded (marked failed) and enqueued for the
        async worker (audit + email alert if that severity's Alert is on), then
        DlpBlockedError is raised (→ 422). Redact: the offending values are
        stashed and applied to the OUTBOUND request by _create_request_record,
        after the original text is stored — so the audit trail and the async
        alert path still see the real content.
        """
        from backend.app.services.dlp_enforcement import (
            prompt_inline_active,
            evaluate_prompt_inline,
        )

        self._pending_prompt_redactions = []
        # Never scan reasoning that cannot be forwarded (see the pre-filter).
        await prefilter_reasoning_history(request)
        if not await prompt_inline_active(self.db):
            return

        text = self._dlp_scan_text(request)
        action = await evaluate_prompt_inline(self.db, text)
        if action is None:
            return

        if action.redactions:
            # Applied downstream, after the original is stored for audit.
            self._pending_prompt_redactions = action.redactions
            return

        blocked = action.block
        # Record the blocked attempt for audit + async alert/email.
        db_request = await self._create_request_record(
            request, user, api_key, http_request, endpoint,
            modality=Modality.EMBEDDING if getattr(request, "input", None) else Modality.CHAT,
            extra_parameters=extra_parameters,
        )
        try:
            await crud.update_request_failed(
                self.db, db_request.id,
                error_message=(
                    f"Blocked by DLP policy ({blocked.severity}): "
                    f"{', '.join(blocked.categories)}"
                ),
            )
            await self.db.commit()
            from backend.app.services.dlp_worker import enqueue_for_dlp, enqueue_text_for_dlp
            original = self._unstored_text(request)
            if original:
                await enqueue_text_for_dlp(db_request.id, original)
            else:
                await enqueue_for_dlp(db_request.id)
        except Exception:
            logger.warning("dlp_block_audit_failed", request_id=getattr(db_request, "id", None))
        raise blocked

    def redact_for_search(self, text: str) -> str:
        """``text`` without what enforce_prompt_dlp found, for a web search that
        runs before the request itself is redacted and sent."""
        from backend.app.services.dlp_enforcement import redact_text

        return redact_text(text, self._pending_prompt_redactions)

    @classmethod
    def _unstored_text(cls, request: Any) -> Optional[str]:
        """The text of an embedding request, None for any other. The alert
        worker reads the stored request, and this text is never stored, so it
        has to be handed over (it stays in memory)."""
        return cls._dlp_scan_text(request) if getattr(request, "input", None) else None

    @staticmethod
    def _apply_prompt_redactions(request: Any, redactions: list) -> None:
        """Redact offending values in the OUTBOUND canonical request in place.

        Walks message contents (str or multimodal text parts), an earlier
        turn's reasoning (scanned too, and forwarded when the policy keeps it),
        the raw prompt and an embedding's input: everything _dlp_scan_text
        reads. The audit record is built from the original before this runs, so
        only what is dispatched to the backend is altered.
        """
        from backend.app.services.dlp_enforcement import redact_text

        for msg in getattr(request, "messages", None) or []:
            if isinstance(getattr(msg, "reasoning", None), str):
                msg.reasoning = redact_text(msg.reasoning, redactions)
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                msg.content = redact_text(content, redactions)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = redact_text(part["text"], redactions)
                    elif getattr(part, "text", None) and isinstance(part.text, str):
                        part.text = redact_text(part.text, redactions)
        for name in ("prompt", "input"):
            value = getattr(request, name, None)
            if isinstance(value, str):
                setattr(request, name, redact_text(value, redactions))
            elif isinstance(value, list):
                setattr(request, name, [redact_text(v, redactions) if isinstance(v, str) else v for v in value])

    @staticmethod
    def _apply_response_redactions(response: Any, redactions: list) -> None:
        """Redact offending values in the OUTBOUND response dict in place.

        Mirrors _response_scan_text's shape coverage. Applied AFTER the original
        response is persisted, so only what the caller receives is altered.
        """
        from backend.app.services.dlp_enforcement import redact_text

        if not isinstance(response, dict):
            return
        for ch in response.get("choices", []) or []:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                msg["content"] = redact_text(msg["content"], redactions)
            if isinstance(ch.get("text"), str):
                ch["text"] = redact_text(ch["text"], redactions)
        msg = response.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            msg["content"] = redact_text(msg["content"], redactions)
        if isinstance(response.get("response"), str):
            response["response"] = redact_text(response["response"], redactions)

    @staticmethod
    def _response_scan_text(response: Any) -> Optional[str]:
        """Assemble scannable text from a completion response (any dialect).

        Covers OpenAI chat (choices[].message.content), OpenAI/text completion
        (choices[].text), Ollama chat (message.content) and Ollama generate
        (response). Returns None when there's nothing textual to scan.
        """
        if not isinstance(response, dict):
            return None
        parts: List[str] = []
        for ch in response.get("choices", []) or []:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message") or {}
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                parts.append(msg["content"])
            if isinstance(ch.get("text"), str):
                parts.append(ch["text"])
        msg = response.get("message") or {}
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            parts.append(msg["content"])
        if isinstance(response.get("response"), str):
            parts.append(response["response"])
        combined = "\n".join(p for p in parts if p)
        return combined or None

    async def _response_inline_plan(self, response: Any):
        """Return the InlineAction for a response (block or redactions), else None.

        Fast no-op unless an inline response action is active (cached gate).
        """
        from backend.app.services.dlp_enforcement import (
            response_inline_active,
            evaluate_response_inline,
        )

        if not await response_inline_active(self.db):
            return None
        return await evaluate_response_inline(self.db, self._response_scan_text(response))

    async def chat_completion(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        endpoint: str = "/v1/chat/completions",
        skip_quota_check: bool = False,
        extra_parameters: Optional[Dict[str, Any]] = None,
        skip_rpm_check: bool = False,
    ) -> Dict[str, Any]:
        """
        Handle non-streaming chat completion.

        Args:
            request: Canonical chat request
            user: Authenticated user
            api_key: API key used
            http_request: Original HTTP request
            endpoint: Endpoint string recorded on the audit row
            skip_quota_check: Caller already ran _check_quota (the RPM
                check increments a Redis counter, so it must run
                exactly once per request)
            skip_rpm_check: Enforce the token quota but not the per-minute
                request limit — for the chunks of an OCR document that was
                already admitted by services/ocr_admission.py, which bounds
                that work itself. Counting each chunk as a request made big
                documents fail half way for accounts near their limit.

        Returns:
            OpenAI-compatible chat completion response
        """
        # Check quota
        if not skip_quota_check:
            await self._check_quota(user, api_key, check_rpm=not skip_rpm_check, model=request.model)

        # Create audit record
        db_request = await self._create_request_record(
            request, user, api_key, http_request, endpoint,
            extra_parameters=extra_parameters,
        )

        # Propagate request UUID so translators can use it as chunk/response ID
        request.request_id = db_request.request_uuid

        # Create job
        job = self._scheduler.create_job_from_chat_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            # Route and proxy with retry
            response, backend = await self._proxy_with_retry(
                request, job, user, proxy_fn="_proxy_chat_request"
            )

            # Update records. Once the shielded completion starts,
            # _fail_request must not run: cancellation here leaves the
            # shielded write finishing in the background, and a concurrent
            # _fail_request would use the same session mid-transaction
            # (and double-release the scheduler slot).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job
            )

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def stream_chat_completion(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        endpoint: str = "/v1/chat/completions",
        skip_quota_check: bool = False,
        extra_parameters: Optional[Dict[str, Any]] = None,
        as_text_completion: bool = False,
    ) -> AsyncIterator[bytes]:
        """
        Handle streaming chat completion.

        Yields SSE-formatted chunks, in the /v1/completions format with
        ``as_text_completion``.

        ``skip_quota_check`` lets dialect routes pre-flight the quota
        before HTTP 200 headers are committed — this generator only
        runs on first iteration, after the status line is already sent.
        """
        if not skip_quota_check:
            await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, endpoint,
            extra_parameters=extra_parameters,
        )
        # Scalar ids for the detached completion/failure writes, captured
        # synchronously while the row is freshly committed. Past this line the
        # detached path never touches the ORM instance or self.db — see
        # _RequestIds (the race, and the lock invariant it relies on).
        request_ids = _RequestIds.of(db_request)

        # Propagate request UUID so translators can use it as chunk ID
        request.request_id = db_request.request_uuid

        job = self._scheduler.create_job_from_chat_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        full_content = ""
        chunk_count = 0
        routed_backend = None
        last_finish_reason = None
        inflight_chars = 0
        inflight_total_tokens = 0
        real_usage = None  # populated from the backend's usage chunk, if present
        completed = False
        completion_started = False
        coalescer = StreamCoalescer(
            self._settings.stream_coalesce_events,
            self._settings.stream_coalesce_ms,
        )

        try:
            async for chunk, backend in self._proxy_stream_with_retry(
                request, job, user, proxy_fn="_proxy_stream_request"
            ):
                routed_backend = backend

                # The vLLM translator yields wire-shaped dicts (hot path);
                # the Ollama translator still yields Pydantic chunks.
                if not isinstance(chunk, dict):
                    chunk = chunk.model_dump(exclude_none=True, by_alias=True)

                usage = chunk.get("usage")
                choices = chunk.get("choices") or []

                # vLLM's include_usage chunk carries real token counts with
                # empty choices; Ollama's final chunk has usage AND choices.
                # Always capture usage for accounting; forward the usage-only
                # chunk to the client only if they asked via
                # stream_options.include_usage (otherwise the client-visible
                # stream is unchanged).
                if usage is not None:
                    real_usage = UsageInfo(**usage)
                    if not choices and not getattr(request, "include_usage", False):
                        continue  # internal-only; suppress from the client

                chunk_count += 1

                # Accumulate content/reasoning and track finish reason
                force_flush = usage is not None
                for choice in choices:
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        full_content += content
                        inflight_chars += len(content)
                    reasoning = delta.get("reasoning_content")
                    if reasoning:
                        inflight_chars += len(reasoning)
                    if choice.get("finish_reason"):
                        last_finish_reason = choice["finish_reason"]
                        force_flush = True

                # Format as SSE (None keys already omitted, matching the old
                # exclude_none serialization) and coalesce socket writes
                if as_text_completion:
                    chunk = chat_to_text_completion(chunk)
                event = _stream_event(chunk)
                out = coalescer.add(event, force=force_flush)
                if out is not None:
                    yield out

                # Flush estimated tokens to Redis at coalesce-flush
                # boundaries (every 10 chunks when coalescing is disabled)
                if (
                    (out is not None if coalescer.enabled else chunk_count % 10 == 0)
                    and inflight_chars > 0
                ):
                    estimated = inflight_chars // 4
                    if estimated > 0:
                        await incr_inflight_tokens(estimated)
                        inflight_total_tokens += estimated
                        inflight_chars -= estimated * 4

            # Flush remaining chars
            if inflight_chars > 0:
                estimated = inflight_chars // 4
                if estimated > 0:
                    await incr_inflight_tokens(estimated)
                    inflight_total_tokens += estimated

            # Send done signal (drains any coalesced events ahead of it)
            out = coalescer.add(b"data: [DONE]\n\n", force=True)
            if out is not None:
                yield out

            # Update records — shield the entire completion path so that
            # CancelledError from client disconnect after [DONE] cannot
            # interrupt unshielded scheduler awaits before the DB write.
            if routed_backend:
                # Once the shielded completion starts, _fail_request must not
                # run: cancellation of THIS generator leaves the shielded task
                # finishing in the background, and a concurrent _fail_request
                # would flip the completed row back to failed and release the
                # scheduler slot twice.
                completion_started = True
                await asyncio.shield(self._complete_streaming_request(
                    request_ids, routed_backend.id, full_content, chunk_count, job,
                    finish_reason=last_finish_reason,
                    usage=real_usage,
                ))

            completed = True
        except HTTPException as e:
            # Backend returned a 4xx error. If no chunks have been yielded,
            # we can emit the error as an SSE event so the client gets a
            # clean error message instead of a truncated chunked response.
            backend_id = routed_backend.id if routed_backend else None
            try:
                await asyncio.shield(self._fail_request(
                    None, backend_id, str(e.detail), job, request_ids=request_ids,
                ))
            except BaseException:
                pass
            await _scan_unfinished(request_ids, e)
            # Drain coalesced events so they precede the error event
            pending = coalescer.flush()
            if pending is not None:
                yield pending
            error_body = json.dumps({"error": {
                "message": _error_message(e.detail), "type": "backend_error", "code": e.status_code,
            }})
            yield f"data: {error_body}\n\ndata: [DONE]\n\n".encode()
        except BaseException as e:
            # BaseException catches CancelledError (not a subclass of Exception
            # in Python 3.9+) and GeneratorExit from client disconnects — both
            # of which would otherwise leak the scheduler queue depth counter.
            backend_id = routed_backend.id if routed_backend else None
            if not completion_started:
                try:
                    await asyncio.shield(self._fail_request(
                        None, backend_id, str(e), job, request_ids=request_ids,
                    ))
                except BaseException:
                    pass
            # Mid-stream backend failure: drain token events the backend
            # already delivered so the client's truncated stream matches
            # main's per-event write behavior. Never yield for
            # CancelledError/GeneratorExit — the client is gone, and
            # yielding after GeneratorExit raises RuntimeError.
            if not isinstance(e, (asyncio.CancelledError, GeneratorExit)):
                pending = coalescer.flush()
                if pending is not None:
                    yield pending
            raise
        finally:
            # Always clean up inflight counter — handles normal completion,
            # exceptions, and client disconnects (GeneratorExit)
            if inflight_total_tokens > 0:
                await decr_inflight_tokens(inflight_total_tokens)

    async def embedding(
        self,
        request: CanonicalEmbeddingRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
    ) -> Dict[str, Any]:
        """Handle embedding request."""
        await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/v1/embeddings",
            modality=Modality.EMBEDDING
        )

        job = self._scheduler.create_job_from_embedding_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            response, backend = await self._proxy_with_retry(
                request, job, user,
                modality=Modality.EMBEDDING,
                proxy_fn="_proxy_embedding_request",
            )

            # Gate _fail_request once the shielded completion starts
            # (same session-race rationale as chat_completion).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job,
                modality=Modality.EMBEDDING
            )

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def rerank(
        self,
        request: CanonicalRerankRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
    ) -> Dict[str, Any]:
        """Handle rerank request."""
        await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/v1/rerank",
            modality=Modality.RERANKING
        )

        job = self._scheduler.create_job_from_rerank_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            response, backend = await self._proxy_with_retry(
                request, job, user,
                modality=Modality.RERANKING,
                proxy_fn="_proxy_rerank_request",
            )

            # Gate _fail_request once the shielded completion starts
            # (same session-race rationale as chat_completion).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job,
                modality=Modality.RERANKING
            )

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def score(
        self,
        request: CanonicalScoreRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
    ) -> Dict[str, Any]:
        """Handle score request."""
        await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/v1/score",
            modality=Modality.RERANKING
        )

        job = self._scheduler.create_job_from_score_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            response, backend = await self._proxy_with_retry(
                request, job, user,
                modality=Modality.RERANKING,
                proxy_fn="_proxy_score_request",
            )

            # Gate _fail_request once the shielded completion starts
            # (same session-race rationale as chat_completion).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job,
                modality=Modality.RERANKING
            )

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def image_generation(
        self,
        request: CanonicalImageRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        skip_quota_check: bool = False,
    ) -> Dict[str, Any]:
        """Handle image generation request. ``skip_quota_check`` as in
        stream_chat_completion: the image routes check before the policy judge."""
        started = time.monotonic()
        if not skip_quota_check:
            await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/v1/images/generations",
            modality=Modality.IMAGE_GENERATION
        )

        job = self._scheduler.create_job_from_image_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            response, backend = await self._proxy_with_retry(
                request, job, user,
                modality=Modality.IMAGE_GENERATION,
                proxy_fn="_proxy_image_request",
            )

            # Gate _fail_request once the shielded completion starts
            # (same session-race rationale as chat_completion).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job,
                modality=Modality.IMAGE_GENERATION
            )

            # `background: "transparent"`: cut the finished picture(s) out.
            # After completion on purpose, so the diffusion worker's slot is
            # already free while the matting server works.
            await self._apply_image_background(request, response, started)

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def ollama_chat(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
    ) -> Dict[str, Any]:
        """Handle Ollama chat request (non-streaming)."""
        await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/api/chat"
        )

        job = self._scheduler.create_job_from_chat_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        completion_started = False
        try:
            response, backend = await self._proxy_with_retry(
                request, job, user, proxy_fn="_proxy_ollama_chat"
            )

            # Gate _fail_request once the shielded completion starts
            # (same session-race rationale as chat_completion).
            completion_started = True
            await self._complete_request(
                db_request, backend.id, response, job,
                usage=_ollama_usage(response),
            )

            return response

        except BaseException as e:
            if not completion_started:
                try:
                    await self._fail_request(db_request, None, str(e), job)
                except Exception:
                    pass
            raise

    async def stream_ollama_chat(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        skip_quota_check: bool = False,
        as_generate: bool = False,
    ) -> AsyncIterator[bytes]:
        """Handle streaming Ollama chat request. ``skip_quota_check`` as in
        stream_chat_completion; ``as_generate`` gives /api/generate's format."""
        if not skip_quota_check:
            await self._check_quota(user, api_key, model=request.model)

        db_request = await self._create_request_record(
            request, user, api_key, http_request, "/api/chat"
        )
        # Scalar ids for the detached writes — see stream_chat_completion.
        request_ids = _RequestIds.of(db_request)

        job = self._scheduler.create_job_from_chat_request(
            request, user.id, api_key.id
        )
        job.request_id = db_request.request_uuid

        full_content = ""
        chunk_count = 0
        routed_backend = None
        inflight_chars = 0
        inflight_total_tokens = 0
        last_finish_reason = None
        last_line: Dict[str, Any] = {}  # it has the token counts
        completion_started = False
        coalescer = StreamCoalescer(
            self._settings.stream_coalesce_events,
            self._settings.stream_coalesce_ms,
        )

        try:
            async for chunk_data, backend in self._proxy_stream_with_retry(
                request, job, user, proxy_fn="_proxy_ollama_stream"
            ):
                routed_backend = backend
                chunk_count += 1

                if "message" in chunk_data:
                    content = chunk_data["message"].get("content", "")
                    full_content += content
                    inflight_chars += len(content)
                    thinking = chunk_data["message"].get("thinking", "")
                    if thinking:
                        inflight_chars += len(thinking)

                done = bool(chunk_data.get("done"))
                if done:
                    last_finish_reason = chunk_data.get("done_reason", "stop")
                    last_line = chunk_data

                if as_generate:
                    chunk_data = self._ollama_chat_to_generate(chunk_data)

                # Coalesce NDJSON line writes; the final (done) chunk
                # always flushes
                out = coalescer.add(
                    (json.dumps(chunk_data) + "\n").encode(), force=done
                )
                if out is not None:
                    yield out

                # Flush estimated tokens to Redis at coalesce-flush
                # boundaries (every 10 chunks when coalescing is disabled)
                if (
                    (out is not None if coalescer.enabled else chunk_count % 10 == 0)
                    and inflight_chars > 0
                ):
                    estimated = inflight_chars // 4
                    if estimated > 0:
                        await incr_inflight_tokens(estimated)
                        inflight_total_tokens += estimated
                        inflight_chars -= estimated * 4

            # Drain any events still buffered (backend stream ended
            # without a done chunk)
            out = coalescer.flush()
            if out is not None:
                yield out

            # Flush remaining chars
            if inflight_chars > 0:
                estimated = inflight_chars // 4
                if estimated > 0:
                    await incr_inflight_tokens(estimated)
                    inflight_total_tokens += estimated

            if routed_backend:
                # Once the shielded completion starts, _fail_request must not
                # race it (see stream_chat_completion).
                completion_started = True
                await asyncio.shield(self._complete_streaming_request(
                    request_ids, routed_backend.id, full_content, chunk_count, job,
                    finish_reason=last_finish_reason,
                    usage=_ollama_usage(last_line),
                ))
        except HTTPException as e:
            backend_id = routed_backend.id if routed_backend else None
            try:
                await asyncio.shield(self._fail_request(
                    None, backend_id, str(e.detail), job, request_ids=request_ids,
                ))
            except BaseException:
                pass
            await _scan_unfinished(request_ids, e)
            # Drain coalesced events so they precede the error line
            pending = coalescer.flush()
            if pending is not None:
                yield pending
            error_body = json.dumps({"error": _error_message(e.detail)})
            yield (error_body + "\n").encode()
        except BaseException as e:
            # BaseException catches CancelledError and GeneratorExit from
            # client disconnects that would otherwise leak queue depth.
            backend_id = routed_backend.id if routed_backend else None
            if not completion_started:
                try:
                    await asyncio.shield(self._fail_request(
                        None, backend_id, str(e), job, request_ids=request_ids,
                    ))
                except BaseException:
                    pass
            # Mid-stream backend failure: drain token events the backend
            # already delivered so the client's truncated stream matches
            # main's per-event write behavior. Never yield for
            # CancelledError/GeneratorExit — the client is gone, and
            # yielding after GeneratorExit raises RuntimeError.
            if not isinstance(e, (asyncio.CancelledError, GeneratorExit)):
                pending = coalescer.flush()
                if pending is not None:
                    yield pending
            raise
        finally:
            # Always clean up inflight counter — handles normal completion,
            # exceptions, and client disconnects (GeneratorExit)
            if inflight_total_tokens > 0:
                await decr_inflight_tokens(inflight_total_tokens)

    async def stream_ollama_generate(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        skip_quota_check: bool = False,
    ) -> AsyncIterator[bytes]:
        """Handle streaming Ollama generate request."""
        async for chunk in self.stream_ollama_chat(
            request, user, api_key, http_request,
            skip_quota_check=skip_quota_check, as_generate=True,
        ):
            yield chunk

    @staticmethod
    def _ollama_chat_to_generate(answer: Dict[str, Any]) -> Dict[str, Any]:
        """Turn an /api/chat answer, or one line of a streamed one, into
        /api/generate's format: the text in ``response``, not ``message``."""
        msg = answer.get("message") or {}
        result = {k: v for k, v in answer.items() if k != "message"}
        result["response"] = msg.get("content") or ""
        # Preserve thinking/reasoning in generate response
        thinking = msg.get("thinking") or msg.get("reasoning") or msg.get("reasoning_content")
        if thinking:
            result["thinking"] = thinking
        return result

    async def ollama_generate(
        self,
        request: CanonicalChatRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
    ) -> Dict[str, Any]:
        """Handle Ollama generate request (non-streaming)."""
        result = await self.ollama_chat(request, user, api_key, http_request)
        return self._ollama_chat_to_generate(result)

    async def ollama_embedding(
        self,
        request: CanonicalEmbeddingRequest,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        embed: bool = False,
    ) -> Dict[str, Any]:
        """Handle Ollama embedding request.

        With ``embed`` the answer is that of Ollama's /api/embed. Without it, one
        text is answered as Ollama's /api/embeddings does. That endpoint takes no
        list; a list (in ``input``) is answered as its /api/embed does.
        An empty list has nothing to embed, so no model server is asked.
        """
        if request.input == []:
            await self._check_quota(user, api_key, model=request.model)
            return {"model": request.model, "embeddings": [], "prompt_eval_count": 0}
        result = await self.embedding(request, user, api_key, http_request)
        rows = sorted(result.get("data") or [], key=lambda row: row.get("index", 0))
        vectors = [row["embedding"] for row in rows]
        if isinstance(request.input, str) and not embed:
            return {"embedding": vectors[0] if vectors else []}
        if vectors == [[]]:
            vectors = []  # an empty text: Ollama's /api/embed answers with none
        return {
            "model": result.get("model") or request.model,
            "embeddings": vectors,
            "prompt_eval_count": (result.get("usage") or {}).get("prompt_tokens", 0),
        }

    # Flat quota cost per generated image. 0 disables the charge entirely
    # (images then cost nothing), mirroring search.quota_tokens_per_request.
    # The default is one average chat exchange on this cluster — measured at
    # ~10,663 total tokens — so "an image costs about as much as a
    # conversation turn" is a defensible, explainable rule.
    DEFAULT_IMAGE_TOKEN_COST = 10000

    async def _image_token_cost(self) -> int:
        """Configured quota cost per image (img.quota_tokens_per_image)."""
        try:
            from backend.app.db import crud as _crud

            raw = await _crud.get_config_json(
                self.db, "img.quota_tokens_per_image", self.DEFAULT_IMAGE_TOKEN_COST
            )
            cost = int(raw)
        except (TypeError, ValueError):
            return self.DEFAULT_IMAGE_TOKEN_COST
        except Exception:
            # A config read failure must not fail the request that just
            # succeeded; fall back to the default rather than charging nothing.
            logger.warning("image_token_cost_unreadable", exc_info=True)
            return self.DEFAULT_IMAGE_TOKEN_COST
        return max(0, cost)

    async def _check_quota(
        self, user: User, api_key: ApiKey, check_rpm: bool = True, model: Optional[str] = None
    ) -> None:
        """Check if user has sufficient quota (and, unless check_rpm is
        False, is under their aggregate requests-per-minute limit and
        ``model``'s own)."""
        # Reset quota if period expired
        await crud.reset_quota_if_needed(self.db, user.id)

        quota = await crud.get_user_quota(self.db, user.id)
        budget = effective_token_budget(user, quota)
        if quota and budget > 0 and quota.tokens_used >= budget:
            raise token_quota_exceeded(quota, budget)

        if check_rpm:
            await enforce_rpm(user, quota, api_key, model)

    async def _create_request_record(
        self,
        request: Any,
        user: User,
        api_key: ApiKey,
        http_request: Request,
        endpoint: str,
        modality: Modality = Modality.CHAT,
        extra_parameters: Optional[Dict[str, Any]] = None,
    ):
        """Create audit record for the request.

        Commits the pre-inference transaction immediately so no DB locks
        are held during the long-running inference phase.
        """
        messages = None
        prompt = None
        parameters = {}

        # Never store reasoning that cannot be forwarded (see the pre-filter).
        await prefilter_reasoning_history(request)

        # Content capture is policy-gated: with prompt capture off, the
        # audit row keeps metadata (model, tokens, timings) but no
        # message/prompt text and no offloaded image files.  Note the
        # DLP worker scans the STORED content, so disabling capture also
        # disables DLP scanning of that content.
        capture_prompts = (
            self._settings.audit_log_enabled and self._settings.audit_log_prompts
        )
        if capture_prompts:
            if hasattr(request, "messages"):
                messages = [m.model_dump() for m in request.messages]
                # Extract inline base64 images to filesystem to avoid exceeding
                # DB packet limits and bloating audit logs.  Each image is saved
                # under /data/artifacts/request_images/<request_uuid>/ and the
                # audit record stores a lightweight reference instead.
                messages = self._extract_images_from_messages(messages)
            if hasattr(request, "prompt"):
                prompt = request.prompt if isinstance(request.prompt, str) else str(request.prompt)

        # Extract parameters
        for param in ["temperature", "top_p", "max_tokens", "stop"]:
            if hasattr(request, param) and getattr(request, param) is not None:
                parameters[param] = getattr(request, param)

        # Image-specific parameters
        for param in ["n", "size", "num_inference_steps", "guidance_scale", "seed", "background"]:
            if hasattr(request, param) and getattr(request, param) is not None:
                parameters[param] = getattr(request, param)
        # Reasoning controls as the client sent them (the per-model
        # translation happens after routing; see apply_reasoning_policy).
        for param in ["think", "reasoning_effort"]:
            if hasattr(request, param) and getattr(request, param) is not None:
                parameters[param] = getattr(request, param)
        if hasattr(request, "policy_verdict") and request.policy_verdict:
            parameters["policy_verdict"] = request.policy_verdict
        # Dialect-supplied extras (e.g. the public resp_* id of a
        # /v1/responses call, so audit rows are searchable by the id
        # the client saw).
        if extra_parameters:
            parameters.update(extra_parameters)

        response_format = None
        if hasattr(request, "response_format") and request.response_format:
            rf = request.response_format
            if hasattr(rf, "model_dump"):
                response_format = rf.model_dump()
            else:
                response_format = {"type": str(rf)}

        db_request = await crud.create_request(
            db=self.db,
            user_id=user.id,
            api_key_id=api_key.id,
            endpoint=endpoint,
            model=request.model,
            modality=modality,
            is_streaming=getattr(request, "stream", False),
            messages=messages,
            prompt=prompt,
            parameters=parameters,
            response_format=response_format,
            client_ip=self._get_client_ip(http_request),
            user_agent=http_request.headers.get("user-agent"),
        )

        # Commit pre-inference writes (request INSERT, any quota changes)
        # so no row locks are held during the long-running inference phase.
        # expire_on_commit=False ensures db_request.id remains accessible.
        await self.db.commit()

        # DLP prompt redaction: the audit row above captured the ORIGINAL text;
        # now strip the offending values from the request that is dispatched to
        # the backend, so the model never sees them. The async worker still
        # scans the stored original, so alerting is unaffected.
        if self._pending_prompt_redactions:
            try:
                original = self._unstored_text(request)
                self._apply_prompt_redactions(request, self._pending_prompt_redactions)
                if original:
                    from backend.app.services.dlp_worker import enqueue_text_for_dlp
                    await enqueue_text_for_dlp(db_request.id, original)
            except Exception:
                logger.warning("dlp_prompt_redaction_failed",
                               request_id=getattr(db_request, "id", None))
            finally:
                self._pending_prompt_redactions = []

        return db_request

    def _extract_images_from_messages(self, messages: list) -> list:
        """
        Extract inline base64 images from serialized messages and save them
        to the filesystem.  Replaces the image data in the messages dict with
        a lightweight reference containing the storage path and size.

        This prevents large multimodal requests (OCR, vision) from exceeding
        MariaDB's max_allowed_packet and from bloating the audit log.
        """
        import base64 as _b64
        from pathlib import Path

        images_dir = None  # lazily created
        img_idx = 0

        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue

                # Handle image_url blocks with data: URIs
                iu = block.get("image_url")
                if isinstance(iu, dict) and isinstance(iu.get("url"), str):
                    url = iu["url"]
                    if url.startswith("data:") and len(url) > 1024:
                        if images_dir is None:
                            images_dir = self._make_request_images_dir()
                        path = self._save_audit_image(
                            images_dir, img_idx, url
                        )
                        img_idx += 1
                        iu["url"] = f"file://{path}"
                        iu["_stored_size_bytes"] = path.stat().st_size if path.exists() else 0

                # Handle image_base64 blocks
                if block.get("type") == "image_base64" and isinstance(block.get("data"), str):
                    data = block["data"]
                    if len(data) > 1024:
                        if images_dir is None:
                            images_dir = self._make_request_images_dir()
                        media_type = block.get("media_type", "image/png")
                        ext = media_type.split("/")[-1].split(";")[0]
                        path = images_dir / f"{img_idx}.{ext}"
                        try:
                            path.write_bytes(_b64.b64decode(data))
                        except Exception:
                            pass
                        img_idx += 1
                        block["data"] = f"file://{path}"
                        block["_stored_size_bytes"] = path.stat().st_size if path.exists() else 0

        return messages

    def _make_request_images_dir(self):
        """Create and return a directory for storing audit images."""
        import uuid as _uuid
        from pathlib import Path

        base = Path(self._settings.artifact_storage_path) / "request_images"
        dirname = _uuid.uuid4().hex[:16]
        img_dir = base / dirname
        img_dir.mkdir(parents=True, exist_ok=True)
        return img_dir

    @staticmethod
    def _save_audit_image(images_dir, idx: int, data_url: str):
        """Save a data: URI image to the filesystem. Returns the Path."""
        import base64 as _b64

        # Parse data:image/png;base64,AAAA...
        header, _, b64_data = data_url.partition(",")
        # Extract extension from media type
        media = header.split(":")[1].split(";")[0] if ":" in header else "image/png"
        ext = media.split("/")[-1]
        if ext not in ("png", "jpeg", "jpg", "webp", "gif", "tiff", "bmp"):
            ext = "png"
        path = images_dir / f"{idx}.{ext}"
        try:
            path.write_bytes(_b64.b64decode(b64_data))
        except Exception:
            # If decode fails, write raw truncated reference
            path.write_bytes(b"(decode failed)")
        return path

    @staticmethod
    def _get_client_ip(http_request: Request) -> Optional[str]:
        """Extract the real client IP from proxy headers, falling back to direct connection."""
        forwarded_for = http_request.headers.get("x-forwarded-for")
        if forwarded_for:
            # X-Forwarded-For is comma-separated; first entry is the original client
            return forwarded_for.split(",")[0].strip()
        real_ip = http_request.headers.get("x-real-ip")
        if real_ip:
            return real_ip.strip()
        return http_request.client.host if http_request.client else None

    async def _route_request(
        self,
        job: Job,
        user: User,
        modality: Optional[Modality] = None,
        exclude_backend_ids: Optional[Set[int]] = None,
        max_wait: Optional[float] = None,
    ):
        """Route request to a backend, waiting for capacity if needed.

        Args:
            max_wait: Maximum seconds to wait for capacity.  ``None`` (default)
                uses ``backend_request_timeout / 2``.  Pass ``0`` to fail
                immediately if no backend is available right now.
        """
        with _tracer.start_as_current_span(
            "mindrouter.route_request",
            attributes={
                "mindrouter.model": job.model,
                "mindrouter.request_id": job.request_id or "",
            },
        ):
            return await self._route_request_inner(
                job, user, modality, exclude_backend_ids, max_wait,
            )

    async def _await_routable_backends(
        self, model: str, modality: Optional[Modality], wait: bool
    ) -> list:
        """No HEALTHY backend serves ``model`` right now: tell why.

        A name the fleet does not have is a 404 at once.  A configured model
        with no healthy backend is usually a short gap (a re-enabled backend
        waiting for its first health check, a health flap), so look again a
        few times (``model_lookup_retry_*``), and return the backends if one
        comes back -- but only while some backend could come back on its
        own: one an admin disabled or is draining will not, so that is
        answered at once.  Otherwise 503 + Retry-After, as the API surfaces
        answer a configured-but-down model (api/model_availability.py), never
        404 "not found": callers that bypass those checks (OCR chunks,
        dashboard chat, a request whose backend went down after the check)
        were told the model does not exist (and OCR, since 2.9.95, does not
        retry a 4xx).
        Holds no session of its own while it waits (the registry opens short
        ones); callers must not hold one either -- every routed path commits
        the request session first (_create_request_record; the OCR endpoints
        and dashboard chat before perform_ocr).
        """
        statuses = await self._registry.get_model_backend_statuses(model, modality)
        if not statuses:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Model '{model}' not found",
            )
        if BackendStatus.HEALTHY in statuses:
            # One turned healthy between the two queries: use it now.
            backends = await self._registry.get_backends_with_model(model, modality)
            if backends:
                return backends
        # Forced offline, the pollers are stopped: nothing comes back by itself.
        may_recover = (
            bool(statuses & _SELF_RECOVERING_STATUSES)
            and getattr(self._registry, "is_force_offline", False) is not True
        )
        attempts = (
            max(0, int(self._settings.model_lookup_retry_attempts))
            if wait and may_recover else 0
        )
        pause = max(0.0, float(self._settings.model_lookup_retry_pause_seconds))
        for attempt in range(1, attempts + 1):
            await asyncio.sleep(pause)
            backends = await self._registry.get_backends_with_model(model, modality)
            if backends:
                logger.info(
                    "model_lookup_transient_recovered", model=model, attempt=attempt
                )
                return backends
        logger.warning(
            "model_lookup_unavailable", model=model, attempts=attempts,
            may_recover=may_recover,
        )
        raise ModelUnavailableError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=MODEL_UNAVAILABLE_MESSAGE.format(model=model),
            headers={"Retry-After": str(MODEL_UNAVAILABLE_RETRY_AFTER_SECONDS)},
        )

    async def _route_request_inner(
        self,
        job: Job,
        user: User,
        modality: Optional[Modality] = None,
        exclude_backend_ids: Optional[Set[int]] = None,
        max_wait: Optional[float] = None,
    ):
        # Get backends that support the model
        backends = await self._registry.get_backends_with_model(
            job.model, modality
        )

        if not backends:
            # Failover attempts (max_wait=0) fail fast, as they do for capacity.
            backends = await self._await_routable_backends(
                job.model, modality, wait=max_wait != 0
            )

        # Filter out circuit-broken backends
        available = []
        for b in backends:
            if await self._registry.is_backend_available(b.id):
                available.append(b)
        if available:
            backends = available

        # Get models for each backend
        backend_models = {}
        for backend in backends:
            backend_models[backend.id] = await self._registry.get_backend_models(
                backend.id
            )

        # Get GPU utilizations and latency EMAs
        gpu_utilizations = await self._registry.get_gpu_utilizations()
        latency_emas = await self._latency_tracker.get_all_latencies()

        # Compute user weight (needed for submit and priority recomputation)
        user_weight = 1.0
        if hasattr(user, 'group') and user.group:
            user_weight = float(user.group.scheduler_weight)
        # Plain non-locking SELECT on the request session. Streaming requests
        # reach here after _create_request_record committed, and
        # _proxy_stream_with_retry ends this read transaction right after
        # routing; read the LOCK INVARIANT on _RequestIds before adding any
        # write or locking read.
        sched_quota = await crud.get_user_quota(self.db, user.id)
        if sched_quota and sched_quota.weight_override:
            user_weight = float(sched_quota.weight_override)

        # Submit to scheduler (only on first attempt — not on retries)
        if not exclude_backend_ids:
            await self._scheduler.submit_job(job, user_role=user.role.value, user_weight=user_weight)

        # Retry loop: wait for capacity instead of immediately 503-ing
        # Use half the backend timeout for routing, leaving the rest for inference
        route_timeout = max_wait if max_wait is not None else self._settings.backend_request_timeout / 2
        deadline = time.monotonic() + route_timeout
        last_reason = ""
        waiter_registered = False

        while True:
            try:
                decision = await self._scheduler.route_job(
                    job, backends, backend_models, gpu_utilizations,
                    exclude_backend_ids=exclude_backend_ids,
                    latency_emas=latency_emas,
                )
            except Exception:
                if waiter_registered:
                    self._scheduler.unregister_waiter(job)
                await self._scheduler.cancel_job(job.request_id)
                raise

            if decision.success:
                if waiter_registered:
                    self._scheduler.unregister_waiter(job)
                return decision.backend, backend_models.get(decision.backend.id, [])

            last_reason = decision.reason

            # Determine if this is a transient capacity issue (worth retrying)
            # or a permanent failure (fail immediately).
            # ONLY an explicit no_capacity constraint — where a backend could
            # serve the request once a slot opens — is transient.  Everything
            # else (missing model, wrong modality, no backends at all) is
            # permanent and must not enter the wait loop.
            capacity_issue = False
            if decision.all_scores:
                for s in decision.all_scores:
                    if s.failed_constraints == ["no_capacity"]:
                        capacity_issue = True
                        break

            if not capacity_issue:
                if waiter_registered:
                    self._scheduler.unregister_waiter(job)
                await self._scheduler.cancel_job(job.request_id)

                # Collect failed constraints for a user-friendly error message
                all_failed = set()
                for s in (decision.all_scores or []):
                    if s.failed_constraints:
                        all_failed.update(s.failed_constraints)

                if "modality_not_supported" in all_failed:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Model '{job.model}' does not support multimodal/image input",
                    )
                elif "structured_output_not_supported" in all_failed:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Model '{job.model}' does not support structured output",
                    )
                else:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail=f"No suitable backend: {last_reason}",
                    )

            # Register as waiter on first capacity failure
            if not waiter_registered:
                self._scheduler.register_waiter(job)
                waiter_registered = True

            # Check deadline
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._scheduler.unregister_waiter(job)
                await self._scheduler.cancel_job(job.request_id)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"No backend capacity available (waited {route_timeout}s)",
                )

            # Wait for a slot to open (capped at remaining time)
            wait_time = min(5.0, remaining)
            await self._scheduler.wait_for_capacity(wait_time)

            # Recompute priority with current fair-share state
            await self._scheduler.recompute_priority(
                job, role=user.role.value, weight=user_weight,
            )

            # Priority gate: only the highest-priority waiter for this model
            # proceeds to route_job(); lower-priority waiters yield briefly.
            if not self._scheduler.is_highest_priority_waiter(job):
                await asyncio.sleep(0.1)
                continue

            # Refresh backend state for next attempt
            backends = await self._registry.get_backends_with_model(
                job.model, modality
            )
            if not backends:
                self._scheduler.unregister_waiter(job)
                await self._scheduler.cancel_job(job.request_id)
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=f"No healthy backend is serving '{job.model}' any more",
                )

            # Filter out circuit-broken backends
            available = []
            for b in backends:
                if await self._registry.is_backend_available(b.id):
                    available.append(b)
            if available:
                backends = available

            backend_models = {}
            for backend in backends:
                backend_models[backend.id] = await self._registry.get_backend_models(
                    backend.id
                )
            gpu_utilizations = await self._registry.get_gpu_utilizations()
            latency_emas = await self._latency_tracker.get_all_latencies()

    # ------------------------------------------------------------------
    # Retry-with-failover wrappers
    # ------------------------------------------------------------------

    # Substrings that identify a 5xx caused by the REQUEST rather than the
    # backend: deterministic engine-fatal failures that will reproduce on the
    # next replica. Kept short and specific — the same-error-twice rule below
    # is the general safety net for signatures not listed here.
    # Below this, an error body carries no distinguishing information and the
    # same-error-twice rule is not applied (see _is_request_fault).
    _MIN_FAULT_BODY_CHARS = 40

    _REQUEST_FAULT_SIGNATURES = (
        "enginedeaderror",
        "json_schema_converter",
        "xgrammar",
        "compile_grammar",
        "compile_json_schema",
        "enum array must not be empty",
    )

    @staticmethod
    def _error_fingerprint(exc: Any) -> str:
        """Stable signature for a backend 5xx, for same-error-twice detection."""
        try:
            body = exc.response.text or ""
        except Exception:
            body = str(exc)
        status_code = getattr(getattr(exc, "response", None), "status_code", 0)
        # Drop digits so ids/pids/timestamps do not defeat the comparison.
        normalized = "".join("#" if c.isdigit() else c for c in body[:600])
        return f"{status_code}:{normalized}"

    def _is_request_fault(self, exc: Any, fingerprint: str,
                          last_fingerprint: Optional[str],
                          last_backend_id: Optional[int],
                          backend_id: int) -> bool:
        """Is this 5xx the request's fault rather than the backend's?"""
        # getattr: partial settings objects (tests, trimmed configs) must not
        # crash the retry path — default to detection ON.
        if not getattr(self._settings, "backend_request_fault_detection", True):
            return False
        try:
            body = (exc.response.text or "").lower()
        except Exception:
            body = str(exc).lower()
        if any(sig in body for sig in self._REQUEST_FAULT_SIGNATURES):
            return True
        # Same failure on a different machine == the input is the problem —
        # but only for a DISTINCTIVE error. A bare 500 with an empty body is
        # the generic shape of any upstream failure, so two of them are not
        # evidence of anything; matching on those would turn an ordinary
        # fleet-wide outage into a bogus "your request is invalid".
        if len(body.strip()) < self._MIN_FAULT_BODY_CHARS:
            return False
        return (
            last_fingerprint is not None
            and fingerprint == last_fingerprint
            and last_backend_id is not None
            and last_backend_id != backend_id
        )

    # Substrings of a backend 5xx saying the ENGINE could not parse what the
    # MODEL wrote: vLLM's gpt-oss ("harmony") output parser raises on a
    # malformed message header and answers 500. The backend is healthy and the
    # request is valid; that one sample was malformed. On 2026-11-28/29 a
    # gpt-oss-20b request with a fixed seed hit this on every attempt, and the
    # three attempts on its only backend opened the breaker: the model was
    # unavailable to everyone, again and again, for two hours.
    _OUTPUT_PARSE_SIGNATURES = (
        "unexpected tokens remaining in message header",
        "while expecting start token",
        "harmonyerror",
    )

    _UNPARSEABLE_OUTPUT_DETAIL = {
        "error": {
            "message": (
                "The model's output could not be read by its inference server "
                "(for example, a malformed tool call), and a retry failed the "
                "same way, so it was not retried further. The server is healthy. "
                "A request with a fixed seed produces the same output every "
                "time: change the seed or the conversation and try again."
            ),
            "type": "upstream_error",
            "code": "model_output_unparseable",
        }
    }

    def _is_output_parse_fault(self, exc: Any) -> bool:
        """Is this 5xx the engine failing to parse the model's own output?"""
        try:
            body = (exc.response.text or "").lower()
        except Exception:
            body = str(exc).lower()
        return any(sig in body for sig in self._OUTPUT_PARSE_SIGNATURES)

    async def _charge_live_failure(self, backend_id: int, charged: set) -> None:
        """Count a failure against a backend's circuit breaker, once per request.

        A model with one backend is retried on that same backend, so a request
        that fails identically every time used to charge it once per attempt:
        three attempts reached the breaker threshold, and ONE request made the
        model unavailable to every user. However often a request is retried on
        a backend, it is one piece of evidence against that backend.
        """
        if backend_id in charged:
            return
        charged.add(backend_id)
        await self._registry.report_live_failure(backend_id)

    def _guard_structured_output(self, request: Any) -> None:
        """Reject a schema that would crash the backend's grammar compiler.

        Guided decoding compiles the caller's JSON schema inside the engine,
        and some malformed schemas abort that compiler hard enough to kill the
        worker (vLLM: EngineCore dies -> the whole process restarts). Catching
        it here costs microseconds and keeps one bad request from costing a
        GPU worker — see backend/app/core/schema_guard.py.
        """
        rf = getattr(request, "response_format", None)
        if rf is None:
            return
        from backend.app.core.schema_guard import (
            SchemaRejection,
            validate_canonical_response_format,
        )

        try:
            validate_canonical_response_format(rf)
        except SchemaRejection as exc:
            logger.warning(
                "structured_output_schema_rejected",
                reason=exc.reason,
                path=exc.path,
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "error": {
                        "message": exc.message,
                        "type": "invalid_request_error",
                        "code": "invalid_json_schema",
                    }
                },
            ) from None

    async def _refused_by_server(
        self, error: httpx.HTTPStatusError, job: Job, backend: Backend, attempt: int
    ) -> None:
        """A server answered 401 or 403. It means MindRouter, whose key it does
        not accept, so another server may still answer the user's request. The
        health check marks a server that refuses everything. This one refusal
        is not counted: some servers refuse a single request for what is in it."""
        logger.error(
            "backend_refused_mindrouter",
            backend_id=backend.id,
            status=error.response.status_code,
            attempt=attempt + 1,
            # Only here: the user is told to ask the administrator.
            detail=one_line(error.response.text, 300),
        )
        await self._scheduler.on_job_failed(job, backend.id)

    @staticmethod
    def _was_refused(error: Optional[Exception]) -> bool:
        return (
            isinstance(error, httpx.HTTPStatusError)
            and error.response.status_code in server_keys.REFUSED
        )

    def _raise_if_refused(self, last_error: Optional[Exception]) -> None:
        if self._was_refused(last_error):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=server_keys.REFUSED_DETAIL,
            ) from None

    async def _proxy_with_retry(
        self,
        request,
        job: Job,
        user: User,
        modality: Optional[Modality] = None,
        proxy_fn: str = "_proxy_chat_request",
    ) -> Tuple[Any, Backend]:
        """Execute a proxy call with retry on different backends.

        On timeout, 5xx, or connection error the request is retried on a
        different backend (up to ``backend_retry_max_attempts`` total).
        4xx errors are NOT retried (client errors).

        Returns:
            (response, backend) on success.
        """
        self._guard_structured_output(request)

        span = trace.get_current_span()
        span.set_attribute("mindrouter.model", job.model)
        span.set_attribute("mindrouter.request_id", job.request_id or "")
        max_attempts = self._settings.backend_retry_max_attempts
        tried_backends: Set[int] = set()
        last_error: Optional[Exception] = None
        context_recap_done = False
        # Diffusion jobs get their own (longer) per-attempt budget, and a
        # timeout there is treated as "the job is too big", not "the backend
        # is sick": the worker keeps the slot busy regardless, so re-running
        # the same job on a second and third GPU only multiplies the cost.
        is_image = proxy_fn == "_proxy_image_request"
        attempt_timeout = float(
            self._settings.backend_image_request_timeout
            if is_image
            else self._settings.backend_request_timeout_per_attempt
        )

        # Same-error-on-a-different-backend detection (see
        # backend_request_fault_detection).
        last_5xx_fingerprint: Optional[str] = None
        last_5xx_backend_id: Optional[int] = None
        # Backends this request has already charged (see _charge_live_failure).
        charged_backends: Set[int] = set()
        # Backends that answered 401 or 403: not asked again for this request.
        refused_backends: Set[int] = set()

        for attempt in range(max_attempts):
            # First attempt waits normally for capacity; retries fail fast.
            retry_wait = None if attempt == 0 else 0
            try:
                backend, models = await self._route_request(
                    job, user, modality,
                    exclude_backend_ids=tried_backends or None,
                    max_wait=retry_wait,
                )
            except HTTPException:
                # No routable backends with exclusions — clear exclusions so we
                # can retry a previously-tried backend (e.g. single-backend model
                # with a transient 5xx).
                if tried_backends:
                    tried_backends = set(refused_backends)
                    try:
                        backend, models = await self._route_request(
                            job, user, modality,
                            exclude_backend_ids=tried_backends or None,
                            max_wait=retry_wait,
                        )
                    except HTTPException:
                        # Still no backends — all are circuit-broken.  Fail fast.
                        break
                else:
                    raise

            # The model this attempt hits (the gateway policies below read its row).
            _policy_target = (
                _model_row_for(models, job.model) if models else None
            )
            # Earlier reasoning is kept or dropped first, so the token count
            # below matches what is sent.
            await apply_reasoning_history_policy(request, job.model, _policy_target)

            # Cap max_tokens using actual token count (vLLM /tokenize) or
            # tiktoken estimate (Ollama / fallback).
            cap_context_length = None
            if models and hasattr(request, 'max_tokens'):
                _target = _model_row_for(models, job.model)
                if _target.context_length:
                    cap_context_length = _target.context_length
                    await self.cap_max_tokens(request, backend, cap_context_length)

            # Strip thinking mode for OLLAMA models that don't support it
            # (Ollama 400s if think is set on a non-thinking model). vLLM ignores
            # enable_thinking harmlessly, so never strip there: supports_thinking is
            # discovery-populated and can be stale/inconsistent across replicas,
            # which would otherwise wrongly block a client's opt-in.
            if (backend.engine == BackendEngine.OLLAMA
                    and models and hasattr(request, 'think') and request.think):
                _target = _model_row_for(models, job.model)
                if not getattr(_target, 'supports_thinking', False):
                    request.think = None

            # Gateway reasoning policy (core/reasoning.py): off by default
            # unless the client opts in with a switch OR a level; the level is
            # translated to this model family's own name (gpt-oss: low/medium/
            # high, Qwen3.8: low/medium/xhigh) or dropped when the family has
            # none. gpt-oss has no switch, so it is left to its own default
            # when nothing is said (preserves its reasoning-promotion handling).
            await apply_reasoning_policy(request, job.model, _policy_target, self._settings)
            await apply_sampling_policy(request, job.model)

            # Inject num_ctx for Ollama backends from model config
            if backend.engine == BackendEngine.OLLAMA and models and hasattr(request, 'backend_options'):
                _ctx_target = _model_row_for(models, job.model)
                if _ctx_target.context_length:
                    if request.backend_options is None:
                        request.backend_options = {}
                    enforce = await _get_enforce_num_ctx()
                    if enforce:
                        request.backend_options["num_ctx"] = _ctx_target.context_length
                    else:
                        request.backend_options.setdefault("num_ctx", _ctx_target.context_length)

            tried_backends.add(backend.id)
            start_time = time.monotonic()

            try:
                response = await asyncio.wait_for(
                    getattr(self, proxy_fn)(request, backend),
                    timeout=attempt_timeout,
                )
                # Success — record latency
                elapsed_ms = (time.monotonic() - start_time) * 1000
                await self._registry.report_live_success(backend.id)
                await self._latency_tracker.record_latency(backend.id, elapsed_ms)
                span.set_attribute("mindrouter.backend_id", backend.id)
                span.set_attribute("mindrouter.backend_engine", str(backend.engine))
                span.set_attribute("mindrouter.latency_ms", elapsed_ms)
                span.set_attribute("mindrouter.attempt", attempt + 1)
                return response, backend

            except (asyncio.TimeoutError, httpx.TimeoutException) as e:
                elapsed_ms = (time.monotonic() - start_time) * 1000
                if is_image:
                    # Release the slot but do not blame the backend and do
                    # not retry elsewhere: an image that outran the budget on
                    # a healthy worker will do the same on the next one.
                    logger.warning(
                        "image_backend_timeout",
                        backend_id=backend.id,
                        timeout_s=attempt_timeout,
                        elapsed_ms=elapsed_ms,
                        error=type(e).__name__,
                    )
                    await self._scheduler.on_job_failed(job, backend.id)
                    raise HTTPException(
                        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                        detail=(
                            f"Image generation exceeded {attempt_timeout:.0f}s; "
                            "reduce n, size or num_inference_steps"
                        ),
                    )
                # The per-request httpx client's async-with block closes the
                # TCP connection on cancellation, signalling vLLM to abort
                # the in-progress generation and free the execution slot.
                # A timeout says "this job outran the wall", not "this
                # backend is sick": it only feeds the circuit breaker and
                # only retries on other replicas when configured to.
                await self._scheduler.on_job_failed(job, backend.id)
                if self._settings.backend_timeout_trips_breaker:
                    await self._charge_live_failure(backend.id, charged_backends)
                if not self._settings.backend_retry_on_timeout:
                    logger.warning(
                        "backend_timeout_no_retry",
                        backend_id=backend.id,
                        timeout_s=attempt_timeout,
                        elapsed_ms=elapsed_ms,
                        error=type(e).__name__,
                    )
                    raise HTTPException(
                        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                        detail=(
                            f"Backend attempt exceeded {attempt_timeout:.0f}s; "
                            "use streaming or reduce max_tokens"
                        ),
                    )
                logger.warning(
                    "backend_timeout",
                    backend_id=backend.id,
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    elapsed_ms=elapsed_ms,
                    error=type(e).__name__,
                )
                last_error = e

            except httpx.HTTPStatusError as e:
                if self._was_refused(e):
                    await self._refused_by_server(e, job, backend, attempt)
                    refused_backends.add(backend.id)
                    last_error = e
                elif e.response.status_code >= 500:
                    _fp = self._error_fingerprint(e)
                    if self._is_output_parse_fault(e):
                        # The engine could not parse what the model wrote. The
                        # backend is healthy and the request valid, so the
                        # breaker is never charged. A retry may sample
                        # differently; the same error again is deterministic
                        # (a fixed seed), so stop instead of burning attempts.
                        await self._scheduler.on_job_failed(job, backend.id)
                        if _fp == last_5xx_fingerprint:
                            logger.warning(
                                "backend_5xx_output_unparseable",
                                backend_id=backend.id,
                                attempt=attempt + 1,
                            )
                            raise HTTPException(
                                status_code=status.HTTP_502_BAD_GATEWAY,
                                detail=self._UNPARSEABLE_OUTPUT_DETAIL,
                            ) from None
                        logger.warning(
                            "backend_5xx_output_parse",
                            backend_id=backend.id,
                            status=e.response.status_code,
                            attempt=attempt + 1,
                        )
                        last_5xx_fingerprint = _fp
                        last_5xx_backend_id = backend.id
                        last_error = e
                        continue
                    if self._is_request_fault(
                        e, _fp, last_5xx_fingerprint, last_5xx_backend_id, backend.id
                    ):
                        # Deterministic: it will kill the next replica too.
                        # Release the slot, but do NOT charge the breaker —
                        # the backend did not misbehave, the request did.
                        logger.error(
                            "backend_5xx_request_fault",
                            backend_id=backend.id,
                            status=e.response.status_code,
                            attempt=attempt + 1,
                        )
                        await self._scheduler.on_job_failed(job, backend.id)
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail={
                                "error": {
                                    "message": (
                                        "This request could not be processed by the "
                                        "inference engine and was not retried on other "
                                        "backends, because the same failure would recur. "
                                        "This usually means the request itself is invalid "
                                        "— most often a malformed JSON schema in "
                                        "response_format."
                                    ),
                                    "type": "invalid_request_error",
                                    "code": "request_rejected_by_backend",
                                }
                            },
                        ) from None
                    last_5xx_fingerprint = _fp
                    last_5xx_backend_id = backend.id
                    logger.warning(
                        "backend_5xx",
                        backend_id=backend.id,
                        status=e.response.status_code,
                        attempt=attempt + 1,
                    )
                    await self._scheduler.on_job_failed(job, backend.id)
                    await self._charge_live_failure(backend.id, charged_backends)
                    last_error = e
                else:
                    # 4xx — not retryable, but must release slot
                    await self._scheduler.on_job_failed(job, backend.id)
                    try:
                        detail = e.response.json()
                    except Exception:
                        detail = e.response.text or str(e)

                    # Safety net for the /tokenize gate: a vLLM 400 about
                    # context length means the conservative estimate was too
                    # low — recount exactly and retry once on the same backend.
                    if (
                        not context_recap_done
                        and attempt < max_attempts - 1
                        and cap_context_length
                        and backend.engine == BackendEngine.VLLM
                        and e.response.status_code == 400
                        and _is_context_length_error(detail)
                    ):
                        context_recap_done = True
                        await self.cap_max_tokens(
                            request, backend, cap_context_length, force_exact=True,
                        )
                        tried_backends.discard(backend.id)
                        last_error = e
                        continue

                    logger.warning(
                        "backend_4xx",
                        backend_id=backend.id,
                        status=e.response.status_code,
                        detail=detail,
                    )
                    raise HTTPException(
                        status_code=e.response.status_code,
                        detail=detail,
                    )

            except (httpx.ConnectError, httpx.RemoteProtocolError, ConnectionError) as e:
                logger.warning(
                    "backend_connection_error",
                    backend_id=backend.id,
                    attempt=attempt + 1,
                    error=str(e),
                )
                await self._scheduler.on_job_failed(job, backend.id)
                await self._charge_live_failure(backend.id, charged_backends)
                last_error = e

        self._raise_if_refused(last_error)
        # All attempts exhausted. str() of an httpx timeout is empty, so name
        # the exception class as well — otherwise the audit row reads
        # "Last error: " and says nothing.
        last_desc = (
            f"{type(last_error).__name__}: {last_error}".rstrip(": ")
            if last_error is not None else "none"
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"All {max_attempts} backend attempts failed. Last error: {last_desc}",
        )

    async def _release_request_session(self) -> None:
        """End self.db's read-only routing transaction (streaming path only).

        _route_request_inner's crud.get_user_quota autobegins a transaction on
        the request session, which would otherwise keep its pooled connection
        checked out for the whole stream AND the detached completion / failure
        write — and those writes need a connection of their own
        (_isolated_db_session). A worker whose pool is full of such streams
        then deadlocks on itself: every write waits pool_timeout, fails with a
        non-retryable TimeoutError, and the accounting is lost. Committing here
        returns the connection; nothing is pending (LOCK INVARIANT on
        _RequestIds), expire_on_commit=False keeps loaded attributes, and it
        runs in the generator's own task before any detached write exists, so
        it cannot race get_async_db's teardown.

        Not shielded: a shielded commit could outlive a cancelled generator and
        collide with that teardown. Skipped while this task is being cancelled
        (the client is gone; the teardown releases the connection, whereas a
        commit started now would be interrupted and the connection discarded).
        Best effort: the stream never needs self.db.
        """
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            return
        try:
            await self.db.commit()
        except Exception:
            try:
                await self.db.rollback()
            except Exception:
                pass

    async def _proxy_stream_with_retry(
        self,
        request,
        job: Job,
        user: User,
        proxy_fn: str = "_proxy_stream_request",
        modality: Optional[Modality] = None,
    ) -> AsyncIterator[Tuple[Any, Backend]]:
        """Stream with retry support.

        Retries are only possible BEFORE the first chunk is yielded.
        Once streaming begins, failures are terminal (the client already
        has partial data).

        Yields:
            (chunk, backend) tuples.
        """
        self._guard_structured_output(request)

        span = trace.get_current_span()
        span.set_attribute("mindrouter.model", job.model)
        span.set_attribute("mindrouter.request_id", job.request_id or "")
        span.set_attribute("mindrouter.streaming", True)
        max_attempts = self._settings.backend_retry_max_attempts
        tried_backends: Set[int] = set()
        last_error: Optional[Exception] = None
        context_recap_done = False

        # Same-error-on-a-different-backend detection (see
        # backend_request_fault_detection).
        last_5xx_fingerprint: Optional[str] = None
        last_5xx_backend_id: Optional[int] = None
        # Backends this request has already charged (see _charge_live_failure).
        charged_backends: Set[int] = set()
        # Backends that answered 401 or 403: not asked again for this request.
        refused_backends: Set[int] = set()

        for attempt in range(max_attempts):
            # First attempt waits normally for capacity; retries fail fast.
            retry_wait = None if attempt == 0 else 0
            try:
                backend, _models = await self._route_request(
                    job, user, modality,
                    exclude_backend_ids=tried_backends or None,
                    max_wait=retry_wait,
                )
            except HTTPException:
                if tried_backends:
                    tried_backends = set(refused_backends)
                    try:
                        backend, _models = await self._route_request(
                            job, user, modality,
                            exclude_backend_ids=tried_backends or None,
                            max_wait=retry_wait,
                        )
                    except HTTPException:
                        break
                else:
                    raise
            finally:
                # Routing read the quota on self.db; hand that connection back
                # before streaming, or before the caller's failure write when
                # routing failed (see _release_request_session).
                await self._release_request_session()

            # Earlier reasoning first (see the non-streaming path).
            _policy_target = (
                _model_row_for(_models, job.model) if _models else None
            )
            await apply_reasoning_history_policy(request, job.model, _policy_target)

            # Cap max_tokens (same logic as non-streaming path).
            cap_context_length = None
            if _models and hasattr(request, 'max_tokens'):
                _target = _model_row_for(_models, job.model)
                if _target.context_length:
                    cap_context_length = _target.context_length
                    await self.cap_max_tokens(request, backend, cap_context_length)

            # Strip thinking mode for OLLAMA models that don't support it
            # (see non-streaming path for rationale; never strip on vLLM).
            if (backend.engine == BackendEngine.OLLAMA
                    and _models and hasattr(request, 'think') and request.think):
                _target = _model_row_for(_models, job.model)
                if not getattr(_target, 'supports_thinking', False):
                    request.think = None

            # Gateway reasoning policy (see the non-streaming path).
            await apply_reasoning_policy(request, job.model, _policy_target, self._settings)
            await apply_sampling_policy(request, job.model)

            # Inject num_ctx for Ollama backends from model config
            if backend.engine == BackendEngine.OLLAMA and _models and hasattr(request, 'backend_options'):
                _ctx_target = _model_row_for(_models, job.model)
                if _ctx_target.context_length:
                    if request.backend_options is None:
                        request.backend_options = {}
                    enforce = await _get_enforce_num_ctx()
                    if enforce:
                        request.backend_options["num_ctx"] = _ctx_target.context_length
                    else:
                        request.backend_options.setdefault("num_ctx", _ctx_target.context_length)

            tried_backends.add(backend.id)
            start_time = time.monotonic()
            first_chunk_received = False

            try:
                try:
                    async for chunk in getattr(self, proxy_fn)(request, backend):
                        if not first_chunk_received:
                            first_chunk_received = True
                            ttft_ms = (time.monotonic() - start_time) * 1000
                            await self._registry.report_live_success(backend.id)
                            await self._latency_tracker.record_ttft(backend.id, ttft_ms)
                            span.set_attribute("mindrouter.backend_id", backend.id)
                            span.set_attribute("mindrouter.ttft_ms", ttft_ms)
                            span.set_attribute("mindrouter.attempt", attempt + 1)

                        yield chunk, backend
                    if not first_chunk_received:
                        raise incomplete_stream()   # an end mark and nothing else
                except BackendStreamError as e:
                    if first_chunk_received:
                        logger.warning(
                            "stream_backend_error_event",
                            backend_id=backend.id,
                            status=e.status_code,
                            error=str(e),
                        )
                        # The callers end the stream with this error. A 401 or 403
                        # is about MindRouter's access to the server, not the user's.
                        code = 502 if e.status_code in server_keys.REFUSED else e.status_code
                        raise HTTPException(status_code=code, detail=str(e)) from e
                    # Nothing was sent yet: the same as an answer with this
                    # status, so it is retried or passed on below.
                    raise httpx.HTTPStatusError(
                        str(e),
                        request=httpx.Request("POST", backend.url),
                        # Not json=: that refuses NaN and lone surrogates.
                        response=httpx.Response(e.status_code, content=json.dumps(e.body)),
                    ) from e

                # Stream completed successfully — record total latency
                total_ms = (time.monotonic() - start_time) * 1000
                await self._latency_tracker.record_latency(backend.id, total_ms)
                return

            except (
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.ConnectError,
                httpx.RemoteProtocolError,
                ConnectionError,
            ) as e:
                if first_chunk_received:
                    # Can't retry after streaming started
                    raise

                logger.warning(
                    "stream_backend_failure",
                    backend_id=backend.id,
                    attempt=attempt + 1,
                    error=str(e),
                )
                await self._scheduler.on_job_failed(job, backend.id)
                await self._charge_live_failure(backend.id, charged_backends)
                last_error = e

            except httpx.HTTPStatusError as e:
                if self._was_refused(e):
                    await self._refused_by_server(e, job, backend, attempt)
                    refused_backends.add(backend.id)
                    last_error = e
                    continue
                if e.response.status_code < 500:
                    # 4xx — not retryable, but must release slot
                    await self._scheduler.on_job_failed(job, backend.id)
                    try:
                        detail = e.response.json()
                    except Exception:
                        detail = e.response.text or str(e)

                    # Safety net for the /tokenize gate (see _proxy_with_retry).
                    # 4xx always precedes the first chunk, so retry is safe.
                    if (
                        not context_recap_done
                        and not first_chunk_received
                        and attempt < max_attempts - 1
                        and cap_context_length
                        and backend.engine == BackendEngine.VLLM
                        and e.response.status_code == 400
                        and _is_context_length_error(detail)
                    ):
                        context_recap_done = True
                        await self.cap_max_tokens(
                            request, backend, cap_context_length, force_exact=True,
                        )
                        tried_backends.discard(backend.id)
                        last_error = e
                        continue

                    logger.warning(
                        "stream_backend_4xx",
                        backend_id=backend.id,
                        status=e.response.status_code,
                        detail=detail,
                    )
                    raise HTTPException(
                        status_code=e.response.status_code,
                        detail=detail,
                    )
                if first_chunk_received:
                    raise
                _fp = self._error_fingerprint(e)
                if self._is_output_parse_fault(e):
                    # See _proxy_with_retry: never charged; stop on a repeat.
                    await self._scheduler.on_job_failed(job, backend.id)
                    if _fp == last_5xx_fingerprint:
                        logger.warning(
                            "stream_backend_5xx_output_unparseable",
                            backend_id=backend.id,
                            attempt=attempt + 1,
                        )
                        raise HTTPException(
                            status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=self._UNPARSEABLE_OUTPUT_DETAIL,
                        ) from None
                    logger.warning(
                        "stream_backend_5xx_output_parse",
                        backend_id=backend.id,
                        status=e.response.status_code,
                        attempt=attempt + 1,
                    )
                    last_5xx_fingerprint = _fp
                    last_5xx_backend_id = backend.id
                    last_error = e
                    continue
                if self._is_request_fault(
                    e, _fp, last_5xx_fingerprint, last_5xx_backend_id, backend.id
                ):
                    # Deterministic — do not hand it to another replica, and
                    # do not charge the breaker for the request's fault.
                    logger.error(
                        "stream_backend_5xx_request_fault",
                        backend_id=backend.id,
                        status=e.response.status_code,
                        attempt=attempt + 1,
                    )
                    await self._scheduler.on_job_failed(job, backend.id)
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail={
                            "error": {
                                "message": (
                                    "This request could not be processed by the "
                                    "inference engine and was not retried on other "
                                    "backends, because the same failure would recur. "
                                    "This usually means the request itself is invalid "
                                    "— most often a malformed JSON schema in "
                                    "response_format."
                                ),
                                "type": "invalid_request_error",
                                "code": "request_rejected_by_backend",
                            }
                        },
                    ) from None
                last_5xx_fingerprint = _fp
                last_5xx_backend_id = backend.id
                logger.warning(
                    "stream_backend_5xx",
                    backend_id=backend.id,
                    status=e.response.status_code,
                    attempt=attempt + 1,
                )
                await self._scheduler.on_job_failed(job, backend.id)
                await self._charge_live_failure(backend.id, charged_backends)
                last_error = e

        self._raise_if_refused(last_error)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"All {max_attempts} streaming attempts failed. Last error: {last_error}",
        )

    # ------------------------------------------------------------------
    # Proxy methods (unchanged — called by retry wrappers above)
    # ------------------------------------------------------------------

    async def _proxy_chat_request(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy chat request to backend."""
        if backend.engine == BackendEngine.OLLAMA:
            payload = OllamaOutTranslator.translate_chat_request(request)
            url = f"{backend.url}/api/chat"
        else:
            payload = VLLMOutTranslator.translate_chat_request(request)
            url = f"{backend.url}/v1/chat/completions"

        payload["stream"] = False

        async with self._make_inference_client() as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = _answer_json(response)

        # Translate response to OpenAI format
        if backend.engine == BackendEngine.OLLAMA:
            canonical = OllamaOutTranslator.translate_chat_response(
                data, request.request_id, request.model
            )
        else:
            thinking_enabled = request.think if request.think is not None else True
            canonical = VLLMOutTranslator.translate_chat_response(
                data, request.request_id,
                thinking_enabled=thinking_enabled,
            )

        result = canonical.model_dump(exclude_none=True, by_alias=True)

        # OpenAI spec requires "content" in message even when null
        for choice in result.get("choices", []):
            msg = choice.get("message")
            if msg is not None and "content" not in msg:
                msg["content"] = None

        # Detect structured output requests where reasoning exhausted the
        # token budget before any content was generated.  Returning a 200
        # with content=None is misleading — the client asked for structured
        # output and got nothing usable.
        if (
            request.response_format
            and request.response_format.type in (ResponseFormatType.JSON_OBJECT, ResponseFormatType.JSON_SCHEMA)
        ):
            choices = result.get("choices", [])
            if choices:
                c = choices[0]
                content = (c.get("message") or {}).get("content")
                finish = c.get("finish_reason")
                if content is None:
                    if finish == "length":
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=(
                                "Structured output was requested but the model's reasoning/thinking "
                                "consumed the entire token budget before generating content. "
                                "Increase max_tokens or use a lower reasoning_effort."
                            ),
                        )
                    elif finish == "stop":
                        raise HTTPException(
                            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=(
                                "Structured output was requested but the model completed without "
                                "generating any content. The model may not support structured "
                                "output with thinking enabled. Try disabling thinking or use a "
                                "different model."
                            ),
                        )

        return result

    @asynccontextmanager
    async def _backend_stream(self, url: str, payload: Dict[str, Any]):
        """POST to a backend and stream the reply under two silence limits.

        * Before the first byte: ``backend_request_timeout_per_attempt``. A
          backend that says nothing at all is hung, and at this point the
          request can still be retried on another replica.
        * After the stream has started: ``backend_stream_idle_timeout``,
          which is longer. A model that buffers a whole tool call before
          sending it (Kimi K3 on vLLM does) is silent for as long as the call
          takes to write: several minutes for a large file. One limit for
          both cut those requests off at the first-byte value.

        Yields the byte iterator. A limit that is hit raises
        ``httpx.ReadTimeout`` with a message saying which one, so the retry
        logic treats it as before and the audit row is not left blank.
        """
        first = float(self._settings.backend_request_timeout_per_attempt)
        idle = max(float(self._settings.backend_stream_idle_timeout), first)
        # httpx's own read timeout sits just above ours, so ours fires first
        # (with a clear message) and httpx's remains a backstop.
        async with self._make_inference_client(read_timeout=idle + 30.0) as client:
            http_request = client.build_request("POST", url, json=payload)
            try:
                async with asyncio.timeout(first):
                    response = await client.send(http_request, stream=True)
            except TimeoutError:
                raise httpx.ReadTimeout(
                    f"backend sent no response within {first:.0f}s", request=http_request
                ) from None
            try:
                if response.status_code >= 400:
                    # The error body is still "before the first byte" as far
                    # as the caller is concerned: a backend (or a proxy in
                    # front of it) that sends an error status and then stalls
                    # must not hold the slot for the long mid-stream limit.
                    try:
                        async with asyncio.timeout(first):
                            await response.aread()
                    except TimeoutError:
                        raise httpx.ReadTimeout(
                            f"backend sent HTTP {response.status_code} but no error body within {first:.0f}s",
                            request=http_request,
                        ) from None
                    response.raise_for_status()
                yield limit_stream_silence(response.aiter_bytes(), first, idle, http_request)
            finally:
                await response.aclose()

    async def _proxy_stream_request(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
    ) -> AsyncIterator[Any]:
        """Proxy streaming request to backend.

        Yields wire-shaped chunk dicts for vLLM backends and
        CanonicalStreamChunk models for Ollama backends; the consumer
        normalizes.
        """
        if backend.engine == BackendEngine.OLLAMA:
            payload = OllamaOutTranslator.translate_chat_request(request)
            url = f"{backend.url}/api/chat"
        else:
            payload = VLLMOutTranslator.translate_chat_request(request)
            url = f"{backend.url}/v1/chat/completions"

        payload["stream"] = True

        async with self._backend_stream(url, payload) as body:
            if backend.engine == BackendEngine.OLLAMA:
                async for chunk in OllamaOutTranslator.translate_chat_stream(
                    body, request.request_id, request.model
                ):
                    yield chunk
            else:
                thinking_enabled = request.think if request.think is not None else True
                async for chunk in whole_tool_calls(VLLMOutTranslator.translate_chat_stream(
                    body, request.request_id, request.model,
                    thinking_enabled=thinking_enabled,
                )):
                    yield chunk

    async def _proxy_embedding_request(
        self,
        request: CanonicalEmbeddingRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy embedding request to backend."""
        if backend.engine == BackendEngine.OLLAMA:
            canonical = await self._ollama_embeddings(request, f"{backend.url}/api/embed")
        else:
            payload = VLLMOutTranslator.translate_embedding_request(request)
            async with self._make_inference_client() as client:
                response = await client.post(f"{backend.url}/v1/embeddings", json=payload)
                response.raise_for_status()
                data = response.json()
            canonical = VLLMOutTranslator.translate_embedding_response(data)

        return canonical.model_dump(exclude_none=True, by_alias=True)

    async def _ollama_embeddings(
        self, request: CanonicalEmbeddingRequest, url: str
    ) -> CanonicalEmbeddingResponse:
        """Ask an Ollama server, for a long list in several requests."""
        texts, groups = request.input, [request]
        if isinstance(texts, list) and len(texts) > OLLAMA_EMBED_TEXTS:
            groups = [
                request.model_copy(update={"input": texts[i:i + OLLAMA_EMBED_TEXTS]})
                for i in range(0, len(texts), OLLAMA_EMBED_TEXTS)
            ]
        rows, tokens = [], 0
        async with self._make_inference_client() as client:
            for group in groups:
                response = await client.post(
                    url, json=OllamaOutTranslator.translate_embedding_request(group))
                if response.status_code == 400 and _OLLAMA_EMBED_SERVER_FAULT.search(response.text):
                    response.status_code = 500  # so that another server is asked
                response.raise_for_status()
                try:
                    answer = OllamaOutTranslator.translate_embedding_response(response.json(), group)
                except BadAnswer as e:
                    # Not retried and not held against the server: it would answer
                    # this request the same way again, and other requests properly.
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail=f"The model server returned {e}",
                    ) from e
                rows += [{**row, "index": len(rows) + i} for i, row in enumerate(answer.data)]
                tokens = min(tokens + answer.usage.prompt_tokens, MAX_COLUMN_INT // 2)
        return CanonicalEmbeddingResponse(
            data=rows, model=request.model,
            usage=UsageInfo(prompt_tokens=tokens, completion_tokens=0, total_tokens=tokens),
        )

    async def _proxy_rerank_request(
        self,
        request: CanonicalRerankRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy rerank request to backend (vLLM only)."""
        if backend.engine == BackendEngine.OLLAMA:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Reranking is not supported on Ollama backends",
            )

        async with self._make_inference_client() as client:
            payload = VLLMOutTranslator.translate_rerank_request(request)
            url = f"{backend.url}/v1/rerank"

            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        canonical = VLLMOutTranslator.translate_rerank_response(data)
        result = canonical.model_dump(exclude_none=True, by_alias=True)

        # vLLM always returns documents; strip them if client asked not to
        if not request.return_documents:
            for r in result.get("results", []):
                r.pop("document", None)

        return result

    async def _proxy_score_request(
        self,
        request: CanonicalScoreRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy score request to backend (vLLM only)."""
        if backend.engine == BackendEngine.OLLAMA:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Scoring is not supported on Ollama backends",
            )

        async with self._make_inference_client() as client:
            payload = VLLMOutTranslator.translate_score_request(request)
            url = f"{backend.url}/v1/score"

            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        canonical = VLLMOutTranslator.translate_score_response(data)
        return canonical.model_dump(exclude_none=True, by_alias=True)

    async def _proxy_image_request(
        self,
        request: CanonicalImageRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy image generation (or reference-edit) to a diffusion backend.

        The backend exposes OpenAI-compatible ``/v1/images/generations`` and, for
        img2img, ``/v1/images/edits``. When the request carries reference image(s)
        it is routed to the edits route.
        """
        payload = DiffusionOutTranslator.translate_image_request(request)
        route = "edits" if request.image else "generations"
        url = f"{backend.url}/v1/images/{route}"

        # Invisible provenance watermark (TrustMark) config. Read BEFORE
        # dispatch, and fail-safe: the image path must never 500 on a config
        # read — the GPU seconds are already spent by the time marking runs,
        # so a DB blip falls back to marking with the defaults.
        from backend.app.services import image_watermark

        wm_text = image_watermark.WATERMARK_DEFAULT_TEXT
        wm_enabled = True
        try:
            from backend.app.db.session import get_async_db_context

            async with get_async_db_context() as wm_db:
                wm_enabled = bool(
                    await crud.get_config_json(wm_db, "img.watermark_enabled", True)
                )
                wm_text = str(
                    await crud.get_config_json(
                        wm_db, "img.watermark_text", image_watermark.WATERMARK_DEFAULT_TEXT
                    )
                )
        except Exception:
            logger.warning("watermark_config_read_failed_using_defaults")
        if image_watermark.validate_watermark_text(wm_text) is not None:
            wm_text = image_watermark.WATERMARK_DEFAULT_TEXT

        # Transparent background: read the matting settings now (the cut-out
        # itself happens after completion, see _apply_image_background). The
        # same fail-safe rule: a failed read means an opaque picture, never
        # a failed one.
        wants_alpha = getattr(request, "background", None) == "transparent"
        if wants_alpha:
            from backend.app.services import image_matting

            try:
                from backend.app.db.session import get_async_db_context

                async with get_async_db_context() as matting_db:
                    self._matting_config = await image_matting.load_config(matting_db)
            except Exception:
                logger.warning("matting_config_read_failed_returning_opaque_image")
                self._matting_config = None
            wants_alpha = bool(self._matting_config and self._matting_config.usable)

        # Watermarking needs the bytes, so force b64 from the backend. This
        # also closes the response_format="url" bypass: url mode returned a
        # RELATIVE link into the backend node's public static mount — dead
        # through the gateway AND an unmarked copy left on the node — so
        # clients get b64_json entries whenever marking is on. A cut-out
        # needs the bytes for the same reason.
        if wm_enabled or wants_alpha:
            payload["response_format"] = "b64_json"

        # Image generation is slow and variable; the attempt budget is the
        # dedicated image setting (the same value _proxy_with_retry enforces
        # from the outside, so neither timer silently shadows the other).
        timeout = float(self._settings.backend_image_request_timeout)

        async with self._make_inference_client() as client:
            response = await client.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            data = response.json()

        canonical = DiffusionOutTranslator.translate_image_response(data)

        # Apply the watermark at the gateway so every diffusion backend and
        # both routes (generations/edits) return marked bytes — and the
        # gallery stores exactly what the client received.
        # apply_watermark_b64 fails open: unmarked beats failed.
        if wm_enabled:
            for item in canonical.data:
                if item.b64_json:
                    item.b64_json = await image_watermark.apply_watermark_b64(
                        item.b64_json, wm_text
                    )

        return canonical.model_dump(exclude_none=True, by_alias=True)

    async def _apply_image_background(
        self, request: CanonicalImageRequest, response: Dict[str, Any], started: Optional[float] = None
    ) -> None:
        """Answer the caller's ``background`` field on a finished response.

        Fails open like the watermark: whatever goes wrong here, the caller
        still gets the (opaque) picture, with ``has_alpha: false``.
        ``started`` is when the request began (time.monotonic): a request
        that waited for a worker or was retried has less time left before
        the front proxy gives up, and the cut-out gets only that.
        """
        background = getattr(request, "background", None)
        if background is None:
            return
        try:
            from backend.app.services import image_matting

            budget = None
            if started is not None:
                budget = image_matting.REQUEST_BUDGET - (time.monotonic() - started)
            await image_matting.apply_background(
                background, response, getattr(self, "_matting_config", None), self._registry, budget
            )
        except Exception:
            logger.exception("image_background_step_failed")
            for item in response.get("data") or []:
                if isinstance(item, dict):
                    item.setdefault("has_alpha", False)
            response.setdefault("background", "opaque")

    async def _proxy_ollama_chat(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
    ) -> Dict[str, Any]:
        """Proxy chat request, return in Ollama format."""
        if backend.engine == BackendEngine.OLLAMA:
            payload = OllamaOutTranslator.translate_chat_request(request)
            payload["stream"] = False
            url = f"{backend.url}/api/chat"
        else:
            payload = VLLMOutTranslator.translate_chat_request(request)
            payload["stream"] = False
            url = f"{backend.url}/v1/chat/completions"

        async with self._make_inference_client() as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            data = _answer_json(response)

        # Convert OpenAI format to Ollama format when backend is not Ollama
        if backend.engine != BackendEngine.OLLAMA:
            thinking_enabled = request.think if request.think is not None else True
            data = self._openai_response_to_ollama(data, thinking_enabled=thinking_enabled)

        # Detect structured output requests where reasoning exhausted the
        # token budget before any content was generated.
        if (
            request.response_format
            and request.response_format.type in (ResponseFormatType.JSON_OBJECT, ResponseFormatType.JSON_SCHEMA)
        ):
            msg = data.get("message", {})
            content = msg.get("content")
            done_reason = data.get("done_reason")
            # Ollama uses done_reason; vLLM-converted uses done_reason from _openai_response_to_ollama
            if not content:
                if done_reason != "stop":
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            "Structured output was requested but the model's reasoning/thinking "
                            "consumed the entire token budget before generating content. "
                            "Increase max_tokens (num_predict) or use a lower reasoning_effort."
                        ),
                    )
                elif msg.get("thinking") or msg.get("reasoning") or msg.get("reasoning_content"):
                    raise HTTPException(
                        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                        detail=(
                            "Structured output was requested but the model completed without "
                            "generating any content. The model may not support structured "
                            "output with thinking enabled. Try disabling thinking or use a "
                            "different model."
                        ),
                    )

        return data

    def _openai_response_to_ollama(
        self, openai_response: Dict, thinking_enabled: bool = True,
    ) -> Dict:
        """Convert a non-streaming OpenAI response to Ollama format."""
        choices = openai_response.get("choices", [])
        message = {"role": "assistant", "content": ""}
        finish_reason = "stop"
        if choices:
            msg = choices[0].get("message", {})
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")

            # vLLM/Qwen3.5 bug: when thinking is disabled the model may
            # put all output into reasoning_content with content empty.
            # Promote reasoning to content in that case.
            if (
                not thinking_enabled and not content and reasoning
                and _reasoning_promotion_applies(openai_response.get("model", ""))
            ):
                content = reasoning
                reasoning = None

            message = {
                "role": msg.get("role", "assistant"),
                "content": content,
            }
            # Pass through thinking/reasoning content
            if reasoning:
                message["thinking"] = reasoning
            finish_reason = choices[0].get("finish_reason", "stop")

            # Pass through tool_calls, converting arguments string → dict
            if "tool_calls" in msg and msg["tool_calls"]:
                ollama_tool_calls = []
                for tc in msg["tool_calls"]:
                    func = tc.get("function", {})
                    args = func.get("arguments", "")
                    if isinstance(args, str):
                        try:
                            args = json.loads(whole_characters(args))
                        except (json.JSONDecodeError, TypeError):
                            args = {}
                    ollama_tool_calls.append({
                        "function": {
                            "name": func.get("name", ""),
                            "arguments": args,
                        },
                    })
                message["tool_calls"] = ollama_tool_calls

        usage = openai_response.get("usage") or {}
        return {
            "model": openai_response.get("model", ""),
            "message": message,
            "done": True,
            "done_reason": finish_reason,
            "total_duration": 0,
            "prompt_eval_count": usage.get("prompt_tokens", 0),
            "eval_count": usage.get("completion_tokens", 0),
        }

    @staticmethod
    def _ollama_stream_end(last: Dict[str, Any], functions: list) -> list:
        """The last lines of a stream from vLLM: its tool calls, if any, and
        the ``done`` line.

        vLLM gives the reason "tool_calls" also when the token limit cut a call
        off. So a call whose arguments are not a complete object is left out,
        so that nobody runs it without them, and the reason becomes "length".
        A call that vLLM closed itself after the cut looks like any other.
        """
        reason = last["done_reason"] or "stop"
        calls = []
        for func in functions:
            text = func["arguments"]
            if not text and (last["done_reason"] != "length" or func is not functions[-1]):
                text = "{}"   # a tool without arguments: only the last call can be cut off
            try:
                args = json.loads(whole_characters(text), strict=False)   # a raw line break in a string is fine
            except json.JSONDecodeError:
                args = text
            if args is None:
                args = {}
            if isinstance(args, dict):
                calls.append({"function": {"name": func["name"], "arguments": args}})
            else:
                reason = "length"
        lines = []
        if calls:
            message = {"role": "assistant", "content": "", "tool_calls": calls}
            lines.append({"model": last["model"], "message": message, "done": False})
        lines.append({**last, "done_reason": reason})
        return lines

    async def _proxy_ollama_stream(
        self,
        request: CanonicalChatRequest,
        backend: Backend,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Proxy streaming request, yield Ollama format chunks.

        Ollama ends a stream with exactly one ``done`` line, which has the
        reason and the token counts. vLLM sends the reason with the last piece
        of text and the counts after it, so for vLLM that line is made here.
        Ollama also sends each tool call whole; vLLM's pieces are put together.
        """
        if backend.engine == BackendEngine.OLLAMA:
            payload = OllamaOutTranslator.translate_chat_request(request)
            payload["stream"] = True
            url = f"{backend.url}/api/chat"
        else:
            payload = VLLMOutTranslator.translate_chat_request(request)
            payload["stream"] = True
            url = f"{backend.url}/v1/chat/completions"

        last: Dict[str, Any] = {
            "model": request.model,
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": None,
        }
        functions: Dict[int, Dict[str, str]] = {}   # vLLM's tool calls by index
        async with self._backend_stream(url, payload) as body:
            buffer = ""
            decoder = Utf8StreamDecoder()   # a character split across chunks must not fail the stream
            async for chunk_bytes in end_last_line(body):
                buffer += decoder.feed(chunk_bytes)

                while "\n" in buffer:
                    line, buffer = buffer.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue

                    # Handle SSE format from vLLM
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            for end in self._ollama_stream_end(last, list(functions.values())):
                                yield end
                            return
                        try:
                            data = json.loads(whole_characters(data_str))
                        except json.JSONDecodeError:
                            continue
                        raise_for_stream_error(data)
                        last["model"] = data.get("model") or last["model"]
                        if data.get("usage"):
                            last["prompt_eval_count"] = data["usage"].get("prompt_tokens", 0)
                            last["eval_count"] = data["usage"].get("completion_tokens", 0)
                        if not data.get("choices"):
                            continue
                        last["done_reason"] = data["choices"][0].get("finish_reason") or last["done_reason"]
                        pieces = (data["choices"][0].get("delta") or {}).get("tool_calls") or []
                        for piece in pieces:
                            func = piece.get("function") or {}
                            whole = functions.setdefault(piece.get("index", 0), {"name": "", "arguments": ""})
                            whole["name"] = whole["name"] or func.get("name") or ""
                            whole["arguments"] += func.get("arguments") or ""
                        # Convert OpenAI chunk to Ollama format
                        thinking_enabled = request.think if request.think is not None else True
                        ollama_chunk = self._openai_chunk_to_ollama(data, thinking_enabled=thinking_enabled)
                        message = ollama_chunk["message"]
                        if pieces and not message["content"] and not message.get("thinking"):
                            continue
                        yield {**ollama_chunk, "done": False}
                    else:
                        # Native Ollama format
                        try:
                            data = json.loads(whole_characters(line))
                        except json.JSONDecodeError:
                            continue
                        raise_for_stream_error(data)
                        yield data
                        if data.get("done"):
                            # Complete, with its token counts. Nothing after
                            # this may turn it into a failed request.
                            return

            # vLLM finished its answer, but the connection closed before [DONE].
            if last["done_reason"]:
                for end in self._ollama_stream_end(last, list(functions.values())):
                    yield end
            else:
                raise incomplete_stream()

    def _openai_chunk_to_ollama(
        self, openai_chunk: Dict, thinking_enabled: bool = True,
    ) -> Dict:
        """Convert OpenAI streaming chunk to Ollama format, without its pieces
        of tool calls (see _proxy_ollama_stream)."""
        choices = openai_chunk.get("choices", [])
        if not choices:
            return {"done": True}

        delta = choices[0].get("delta") or {}
        finish = choices[0].get("finish_reason")

        content = delta.get("content") or ""
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")

        # vLLM/Qwen3.5 bug: when thinking is disabled the model may
        # put all output into reasoning_content with content empty.
        # Promote reasoning to content in that case — but only for models
        # whose template honors the disable switch (see
        # reasoning_promotion_applies); an always-reasoning model's
        # reasoning is genuine and must stay separate.
        if (
            not thinking_enabled and not content and reasoning
            and _reasoning_promotion_applies(openai_chunk.get("model", ""))
        ):
            content = reasoning
            reasoning = None

        message: Dict[str, Any] = {
            "role": delta.get("role", "assistant"),
            "content": content,
        }

        # Pass through thinking/reasoning content
        if reasoning:
            message["thinking"] = reasoning

        return {
            "model": openai_chunk.get("model", ""),
            "message": message,
            "done": finish is not None,
        }

    async def _complete_request(
        self,
        db_request,
        backend_id: int,
        response: Dict,
        job: Job,
        modality: Modality = Modality.CHAT,
        usage: Optional[UsageInfo] = None,
    ) -> None:
        """Complete a request with response data.

        ``usage``: the token counts of an answer that does not have them in a
        ``usage`` field (Ollama's format). They are recorded as they are.
        """
        if usage is not None:
            prompt_tokens, completion_tokens = usage.prompt_tokens, usage.completion_tokens
        else:
            reported = response.get("usage") or {}
            prompt_tokens = reported.get("prompt_tokens") or 0
            completion_tokens = reported.get("completion_tokens") or 0

        # Inline DLP response gate — NON-STREAMING only: a streamed response is
        # already on the wire and cannot be recalled, so it is left to the async
        # alert path. No-op unless an inline response action is active. Block:
        # the generation already finished, so release the slot as completed (no
        # capacity leak), record the block for audit + alert, and raise a
        # DlpBlockedError (→ 422). Redact: strip the offending values from the
        # returned response AFTER the original is persisted below.
        response_redactions: list = []
        if not getattr(db_request, "is_streaming", False):
            plan = await self._response_inline_plan(response)
            if plan is not None and plan.block is not None:
                blocked = plan.block
                await self._scheduler.on_job_completed(
                    job, backend_id, (prompt_tokens + completion_tokens) or None
                )
                try:
                    await crud.update_request_failed(
                        self.db, db_request.id,
                        error_message=(
                            f"Response blocked by DLP policy ({blocked.severity}): "
                            f"{', '.join(blocked.categories)}"
                        ),
                    )
                    await self.db.commit()
                    from backend.app.services.dlp_worker import enqueue_for_dlp
                    await enqueue_for_dlp(db_request.id)
                except Exception:
                    logger.warning(
                        "dlp_response_block_audit_failed",
                        request_id=getattr(db_request, "id", None),
                    )
                raise blocked
            if plan is not None and plan.redactions:
                response_redactions = plan.redactions

        # Estimate if not provided
        tokens_estimated = usage is None and prompt_tokens == 0 and completion_tokens == 0
        if tokens_estimated:
            prompt_tokens = job.estimated_prompt_tokens
            completion_tokens = job.estimated_completion_tokens

        # Image generation is billed at a FLAT configured rate, not by the
        # length of the prompt text.
        #
        # Diffusion backends return no `usage`, so the fallback above charged a
        # token count of the prompt string: a 24-character prompt cost 6 tokens,
        # the same as typing that sentence into chat. But an image occupies one
        # of a handful of max_concurrent=1 diffusion workers for seconds of
        # exclusive GPU time — the scarcest capacity on the cluster — so the
        # metering was inverted: the most expensive request to serve was the
        # cheapest to charge for. See img.quota_tokens_per_image.
        if modality == Modality.IMAGE_GENERATION:
            per_image = await self._image_token_cost()
            if per_image > 0:
                # Charge per image actually returned: an n>1 request costs n
                # times as much, because it occupied the worker n times over.
                images = len(response.get("data") or []) or 1
                prompt_tokens = per_image * images
                completion_tokens = 0
                tokens_estimated = True

        total_tokens = prompt_tokens + completion_tokens

        # Release backend capacity FIRST, before DB writes.
        # This prevents the scheduler queue depth counter from getting stuck
        # if subsequent DB operations fail or hang.
        await self._scheduler.on_job_completed(job, backend_id, total_tokens)

        # Increment live cluster token counter in Redis
        from backend.app.core import redis_client
        await redis_client.incr_cluster_tokens(
            prompt_tokens, completion_tokens, total_tokens
        )

        # Mark the model as loaded so the scheduler prefers this backend
        # for subsequent requests (bridges the 30s discovery poll gap).
        try:
            from backend.app.db.session import get_async_db_context
            async with get_async_db_context() as mark_db:
                await crud.mark_model_loaded(mark_db, backend_id, job.model)
                await mark_db.commit()
        except Exception:
            pass  # Best-effort, don't break the completion path

        # DB bookkeeping — shielded from task cancellation so the commit
        # can't be interrupted mid-flush (which corrupts the session and
        # leaks the connection from the pool). Stores the ORIGINAL response.
        await asyncio.shield(self._do_complete_db(
            db_request, backend_id, response, prompt_tokens,
            completion_tokens, tokens_estimated, total_tokens,
        ))

        # DLP response redaction: original is now persisted (and will be scanned
        # by the async worker for alerting), so strip the offending values from
        # the response object the caller receives.
        if response_redactions:
            try:
                self._apply_response_redactions(response, response_redactions)
            except Exception:
                logger.warning("dlp_response_redaction_failed",
                               request_id=getattr(db_request, "id", None))

    # Attempts for the completion DB transaction. Hot-row deadlocks (quotas
    # under concurrent same-user traffic, MariaDB error 1213) are transient;
    # more than a few retries means something structural. (api_keys is no
    # longer written here — see services/key_usage.py.)
    _COMPLETION_DB_ATTEMPTS = 5

    async def _run_completion_db(
        self, request_id: int, write_once, path: str, isolated: bool = False,
        fallback=None,
    ) -> None:
        """Run a completion DB transaction; retry deadlocks; never raise.

        LOCKS: the completion UPDATE on ``requests`` rewrites secondary
        indexes that start with the ``api_key_id`` / ``user_id`` foreign-key
        columns (``ix_requests_apikey_tokens_covering`` and friends), and
        InnoDB re-validates the foreign key for every such rewrite by taking
        a SHARED lock on the parent ``api_keys`` / ``users`` row. When these
        writers also bumped ``api_keys.usage_count`` after the quota update,
        two same-key completions deadlocked (MariaDB 1213, ~1,400/day on
        prod, 2026-09-30). 2.9.81 fixed that by taking the api_keys X lock
        FIRST — which in turn serialized every same-key completion on that
        row for its whole transaction, and under the 2026-11-05 OCR flood
        ~110 of them queued there holding pooled connections until MariaDB
        refused new ones. Now no writer touches ``api_keys`` at all: key
        usage is counted in memory and written in batches by
        services/key_usage.py. The FK S locks are compatible with each
        other, and nothing in these transactions wants X on api_keys, so
        no cycle can form through that row.

        ``fallback`` (optional coroutine factory): if the transaction still
        loses every retry to a lock error (1213/1205), run it once so the
        request row at least leaves ``queued``. It must be a single-statement
        write on its own session (see _completion_fallback), which cannot
        take part in a deadlock cycle.

        The whole completion write (status flip, response row, quota and key
        usage) is one transaction. A quotas hot-row deadlock aborts it, and
        swallowing that silently loses the response row, the accounting, AND
        the DLP scan while the client already got its 200 — so terminal
        failures are logged loudly and the request is still enqueued for DLP:
        its prompt was committed at creation and can be scanned regardless.

        Takes the scalar request id, not the ORM instance: rollback() expires
        ORM objects, and touching an expired attribute on an async session
        raises MissingGreenlet. write_once must likewise close over scalars
        captured before the first attempt.

        ``isolated=True`` (the streaming path): write_once opens its own
        session per attempt, which its context manager rolls back and closes
        on failure, so self.db — owned by the request lifecycle and possibly
        mid-teardown on another task — is never touched here. With the default
        (the non-streaming path) write_once runs on self.db, which is rolled
        back before a retry as before.
        """
        for attempt in range(1, self._COMPLETION_DB_ATTEMPTS + 1):
            try:
                await write_once()
                return
            except asyncio.CancelledError:
                # Shutdown/cancellation: keep the loud-failure + DLP contract,
                # then propagate — callers must still observe cancellation.
                logger.error(
                    "request_completion_db_failed",
                    request_id=request_id,
                    path=path,
                    error="CancelledError",
                    db_error_code=None,
                    attempts=attempt,
                )
                try:
                    from backend.app.services.dlp_worker import enqueue_for_dlp
                    await enqueue_for_dlp(request_id)
                except Exception:
                    pass
                raise
            except Exception as e:
                if not isolated:
                    try:
                        await self.db.rollback()
                    except Exception:
                        pass
                code = getattr(getattr(e, "orig", None), "args", (None,))[0]
                # Deadlocks (1213) fail fast and retry cheaply. Lock-wait
                # timeouts (1205) pin a pooled connection for the whole wait —
                # retrying them multiplies pool occupancy, so at most one retry.
                retryable = (code == 1213 and attempt < self._COMPLETION_DB_ATTEMPTS) or (
                    code == 1205 and attempt < 2
                )
                if retryable:
                    await asyncio.sleep(0.05 * (2 ** (attempt - 1)))
                    continue
                logger.error(
                    "request_completion_db_failed",
                    request_id=request_id,
                    path=path,
                    error=type(e).__name__,
                    db_error_code=code,
                    attempts=attempt,
                )
                try:
                    from backend.app.services.dlp_worker import enqueue_for_dlp
                    await enqueue_for_dlp(request_id)
                except Exception:
                    pass
                if fallback is not None and code in (1213, 1205):
                    await self._run_completion_fallback(request_id, path, fallback)
                return

    @staticmethod
    def _completion_fallback(
        request_id: int, backend_id, prompt_tokens, completion_tokens,
        tokens_estimated: bool,
    ):
        """Build the last-resort writer for _run_completion_db.

        One UPDATE on the request row, on a fresh isolated session, nothing
        else: it holds no other row while it waits, so it cannot deadlock —
        at worst it queues behind a live transaction's lock and then runs.
        Response row, quota and key accounting are NOT written here (they
        were the statements that lost); the loud request_completion_db_failed
        log above is the signal that accounting for this request is missing.
        """
        async def run() -> None:
            async with _isolated_db_session() as fdb:
                await crud.update_request_completed(
                    fdb, request_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    tokens_estimated=tokens_estimated,
                    backend_id=backend_id,
                )
                await fdb.commit()
        return run

    async def _run_completion_fallback(self, request_id: int, path: str, fallback) -> None:
        try:
            await fallback()
        except asyncio.CancelledError:
            raise
        except Exception as e:
            code = getattr(getattr(e, "orig", None), "args", (None,))[0]
            logger.error(
                "request_completion_fallback_failed",
                request_id=request_id, path=path,
                error=type(e).__name__, db_error_code=code,
            )
            return
        logger.warning(
            "request_completion_fallback_written",
            request_id=request_id, path=path,
        )

    async def _do_complete_db(
        self, db_request, backend_id, response, prompt_tokens,
        completion_tokens, tokens_estimated, total_tokens,
    ) -> None:
        """DB writes for request completion (run inside asyncio.shield)."""
        # Scalars only past this point: a retry's rollback expires the ORM
        # instance and touching it afterwards raises MissingGreenlet.
        request_id = db_request.id
        user_id = db_request.user_id
        api_key_id = db_request.api_key_id

        _record_key_use(api_key_id)

        async def write_once():
            await crud.update_request_completed(
                self.db, request_id,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_estimated=tokens_estimated,
                backend_id=backend_id,
            )

            # OpenAI's format has the answer in ``choices``. Ollama's has it, and
            # the reason why it ended, at the top.
            choice = (response.get("choices") or [{}])[0]
            message = choice.get("message") or response.get("message") or {}
            content = message.get("content")
            if not (
                self._settings.audit_log_enabled
                and self._settings.audit_log_responses
            ):
                content = None

            await crud.create_response(
                self.db, request_id,
                content=content,
                finish_reason=choice.get("finish_reason") or response.get("done_reason"),
            )

            await crud.update_quota_usage(self.db, user_id, total_tokens)

            await self.db.commit()
            # Increment Redis quota only after DB commit succeeds to prevent drift
            await crud.incr_quota_redis(user_id, total_tokens)
            # Enqueue for DLP scanning (best-effort, never affects inference)
            try:
                from backend.app.services.dlp_worker import enqueue_for_dlp
                await enqueue_for_dlp(request_id)
            except Exception:
                pass

        await self._run_completion_db(
            request_id, write_once, "complete",
            fallback=self._completion_fallback(
                request_id, backend_id, prompt_tokens, completion_tokens,
                tokens_estimated,
            ),
        )

    async def _complete_streaming_request(
        self,
        request_ids: _RequestIds,
        backend_id: int,
        content: str,
        chunk_count: int,
        job: Job,
        finish_reason: Optional[str] = None,
        usage=None,
    ) -> None:
        """Complete a streaming request.

        Takes the pre-captured scalar ids, not the ORM row: this runs shielded
        and can outlive the generator — and the request-scoped session — when
        the client disconnects after [DONE] (see _RequestIds).
        """
        tokens_estimated = usage is None
        if usage is not None:
            # Real token counts: from the server's usage chunk, or from the
            # last line of an Ollama-style stream.
            prompt_tokens = usage.prompt_tokens
            completion_tokens = usage.completion_tokens
            total_tokens = usage.total_tokens or (prompt_tokens + completion_tokens)
        else:
            # Fallback: estimate from prompt sizing + generated content length.
            prompt_tokens = job.estimated_prompt_tokens
            completion_tokens = self._scheduler.estimate_tokens(content)
            total_tokens = prompt_tokens + completion_tokens

        # Release backend capacity FIRST
        await self._scheduler.on_job_completed(job, backend_id, total_tokens)

        # Increment live cluster token counter in Redis
        from backend.app.core import redis_client
        await redis_client.incr_cluster_tokens(
            prompt_tokens, completion_tokens, total_tokens
        )

        # Mark the model as loaded so the scheduler prefers this backend
        try:
            from backend.app.db.session import get_async_db_context
            async with get_async_db_context() as mark_db:
                await crud.mark_model_loaded(mark_db, backend_id, job.model)
                await mark_db.commit()
        except Exception:
            pass

        await asyncio.shield(self._do_complete_streaming_db(
            request_ids, backend_id, content, chunk_count,
            prompt_tokens, completion_tokens, total_tokens,
            finish_reason=finish_reason or "stop",
            tokens_estimated=tokens_estimated,
        ))

    async def _do_complete_streaming_db(
        self, request_ids, backend_id, content, chunk_count,
        prompt_tokens, completion_tokens, total_tokens,
        finish_reason: str = "stop",
        *,
        tokens_estimated: bool,
    ) -> None:
        """DB writes for streaming completion (run inside asyncio.shield).

        Detached from the request: every attempt runs on its own isolated
        session using only the pre-captured scalars — never self.db (FastAPI
        may be tearing it down concurrently) and never the ORM db_request.
        """
        request_id, user_id, api_key_id = request_ids

        _record_key_use(api_key_id)

        async def write_once():
            stored_content = content
            async with _isolated_db_session() as wdb:
                await crud.update_request_completed(
                    wdb, request_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    tokens_estimated=tokens_estimated,
                    backend_id=backend_id,
                )

                if not (
                    self._settings.audit_log_enabled
                    and self._settings.audit_log_responses
                ):
                    stored_content = None
                await crud.create_response(
                    wdb, request_id,
                    content=stored_content,
                    chunk_count=chunk_count,
                    finish_reason=finish_reason,
                )

                await crud.update_quota_usage(wdb, user_id, total_tokens)

                await wdb.commit()
            # Increment Redis quota only after DB commit succeeds to prevent drift
            await crud.incr_quota_redis(user_id, total_tokens)
            # Enqueue for DLP scanning (best-effort, never affects inference)
            try:
                from backend.app.services.dlp_worker import enqueue_for_dlp
                await enqueue_for_dlp(request_id)
            except Exception:
                pass

        await self._run_completion_db(
            request_id, write_once, "complete_streaming", isolated=True,
            fallback=self._completion_fallback(
                request_id, backend_id, prompt_tokens, completion_tokens,
                tokens_estimated,
            ),
        )

    async def _fail_request(
        self,
        db_request,
        backend_id: Optional[int],
        error_message: str,
        job: Job,
        request_ids: Optional[_RequestIds] = None,
    ) -> None:
        """Record a failed request.

        Always releases the scheduler slot properly.  If ``backend_id`` is not
        provided explicitly, falls back to ``job.assigned_backend_id`` which is
        set by ``route_job()`` when the slot is acquired.  This prevents slot
        leaks when exceptions occur after routing but before the caller has
        captured the backend reference.

        The streaming generators pass ``request_ids`` (with ``db_request=None``):
        the write then runs on an isolated session from those scalars alone,
        because this shielded task can outlive the generator while FastAPI tears
        down the request-scoped session (see _RequestIds). Every other caller
        passes the ORM ``db_request`` and the write runs on self.db as before.
        """
        # Resolve backend_id from job if not provided
        effective_backend_id = backend_id or getattr(job, "assigned_backend_id", None)

        # Release backend capacity FIRST
        if effective_backend_id:
            await self._scheduler.on_job_failed(job, effective_backend_id)
        else:
            # Job was never routed — just remove from queue
            await self._scheduler.cancel_job(job.request_id)

        await asyncio.shield(
            self._do_fail_db(db_request, error_message, request_ids=request_ids)
        )

    async def _do_fail_db(
        self, db_request, error_message: str,
        request_ids: Optional[_RequestIds] = None,
    ) -> None:
        """DB writes for failed request (run inside asyncio.shield).

        With ``request_ids`` the write runs on an isolated session from the
        scalars alone (streaming path); otherwise on self.db (see _fail_request).
        """
        isolated = request_ids is not None
        if isolated:
            request_id, api_key_id = request_ids.id, request_ids.api_key_id
        else:
            # Scalars up front: if any earlier rollback expired this ORM
            # instance, touching its attributes mid-transaction raises
            # MissingGreenlet.
            try:
                request_id = db_request.id
                api_key_id = db_request.api_key_id
            except Exception:
                logger.error("request_fail_db_skipped", error="expired_orm_instance")
                return

        _record_key_use(api_key_id)

        async def write(session) -> None:
            await crud.update_request_failed(
                session, request_id,
                error_message=error_message,
            )

            await session.commit()

        try:
            if isolated:
                async with _isolated_db_session() as wdb:
                    await write(wdb)
            else:
                await write(self.db)
        except Exception as e:
            if not isolated:
                try:
                    await self.db.rollback()
                except Exception:
                    pass
            logger.error(
                "request_fail_db_failed",
                request_id=request_id,
                error=type(e).__name__,
            )
