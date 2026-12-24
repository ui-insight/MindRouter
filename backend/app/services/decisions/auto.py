############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# services/decisions/auto.py: auto mode on /v1/messages —
#     a decision model picks which catalog model answers the
#     conversation. EXPERIMENTAL, rides decisions.enabled.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Auto mode: ``"model": "auto"`` on the Anthropic Messages endpoint.

The request's conversation is rendered into one state, a decision model
(``decisions.auto_model``, defaulting to ``decisions.default_model``) answers
one ``choice`` question over the candidate models, and the winning model is
returned as ``canonical.model`` for the normal inference path to serve.

The decision engine is reused as-is — ``compile_plan`` + ``decide()`` for
letter scoring on a vLLM model, ``answer()`` for an upstream System One
server — with the same availability, fallback, quota, audit and DLP shape as
``/v1/systemone`` (see decisions_api.py). This module owns only the
auto-specific parts: the state render, the candidate list, the question, and
the decision's own audit row.

Design: docs/anthropic-auto-design.md.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.telemetry.registry import get_registry
from backend.app.db import crud
from backend.app.db.models import Modality
from backend.app.logging_config import get_logger
from backend.app.services import systemone_audit
from backend.app.services.decisions import (
    DecisionBackendError,
    DecisionOutcome,
    get_decision_backend,
    get_decisions_config,
    get_upstream_backend,
)
from backend.app.services.decisions.schema import MAX_OPTIONS, MAX_STATE_CHARS
from backend.app.services.decisions.systemone import (
    SystemOneValidationError,
    compile_plan,
    validate_wire,
)
from backend.app.services.decisions.upstream import SCORE_SEMANTICS_UPSTREAM

logger = get_logger(__name__)

# The internal question id. Never shown to the model (System One's rule).
QUESTION_ID = "answer_model"

# What the decision model is asked, and what each option means.
INSTRUCTIONS = (
    "Which model should answer this conversation? Choose the model best suited "
    "to the task in the state: coding, mathematics, reasoning, long-context "
    "work, or general chat."
)
OPTION_DESCRIPTION = "A chat model served by MindRouter."

# Header the route sets so a client can see which model was picked.
DECISION_HEADER = "x-mindrouter-decision"

# An upstream's reply is checked against the questions it was asked; this
# module asks exactly one, so the check is the same one decisions_api uses.


class AutoModelError(Exception):
    """Auto mode cannot answer this request. ``status_code`` is what the
    route should answer; ``detail`` is the caller-visible message."""

    def __init__(self, status_code: int, detail: str, headers: Optional[dict] = None):
        super().__init__(detail)
        self.status_code, self.detail, self.headers = status_code, detail, headers


@dataclass
class AutoDecision:
    """What the decision leg produced, for the route to carry onward."""

    model: str                       # the catalog model that will answer
    backend_name: str                # "vllm_logprobs" | "systemone_upstream"
    probability: float | None        # the winner's probability, when reported
    fallback: Optional[dict] = None  # {"requested": ..., "reason": ...} when a fallback answered
    decision_id: Optional[str] = None
    truncated: bool = False
    extras: dict = field(default_factory=dict)


def render_conversation(messages: list, system: Any = None) -> str:
    """The conversation as one state string for the decision model.

    Only text participates: an image block contributes nothing (the decision
    model never sees images in v1 — see the design doc §5). Tool calls and
    tool results are rendered as their text payload so a multi-turn tool
    conversation still reads as a conversation.
    """
    parts: list[str] = []
    if system is not None:
        text = _system_text(system)
        if text:
            parts.append(f"system: {_one_line(text)}")
    for msg in messages or []:
        role = getattr(msg, "role", None) or (msg.get("role") if isinstance(msg, dict) else None)
        content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        text = _content_text(content)
        if text:
            parts.append(f"{_role_name(role)}: {_one_line(text)}")
    return "\n".join(parts)


def _system_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        out = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                out.append(block.get("text", ""))
            elif isinstance(block, str):
                out.append(block)
        return " ".join(out)
    return str(system)


def _role_name(role: Any) -> str:
    value = getattr(role, "value", role)
    return str(value or "user")


def _content_text(content: Any) -> str:
    """Text of a canonical (or raw dict) message content: a string, or a list
    of blocks. Images contribute nothing; tool calls and results contribute
    their text payload."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for block in content:
            if isinstance(block, str):
                out.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype == "text":
                    out.append(block.get("text", ""))
                elif btype == "tool_use":
                    out.append(f"[tool call {block.get('name', '')}: {json.dumps(block.get('input', {}), ensure_ascii=False)}]")
                elif btype == "tool_result":
                    out.append(f"[tool result: {_content_text(block.get('content', ''))}]")
            else:
                # Canonical content blocks (TextContent, ImageBase64Content, ...)
                # and canonical tool calls (CanonicalToolCall: id, type,
                # function{name, arguments}).
                btype = getattr(block, "type", None)
                if btype == "text":
                    out.append(getattr(block, "text", ""))
                elif btype in ("image_base64", "image_url"):
                    continue  # images never reach the decision model
                elif btype == "function":
                    fn = getattr(block, "function", None)
                    name = getattr(fn, "name", "") or ""
                    args = getattr(fn, "arguments", "") or ""
                    out.append(f"[tool call {name}: {args}]")
                elif btype == "tool_result":
                    out.append(f"[tool result: {_content_text(getattr(block, 'content', ''))}]")
        return " ".join(part for part in out if part)
    return str(content)


def _one_line(text: str) -> str:
    # Options are listed one per line after their letter; keep each on one.
    return " ".join(str(text).split())


def _truncate_front(text: str, limit: int) -> tuple[str, bool]:
    """Cut from the front (the newest turns matter most for routing) and
    report that a cut happened."""
    if len(text) <= limit:
        return text, False
    return text[-limit:], True


def candidate_models(cfg: dict, registry, chat_models: set[str]) -> list[str]:
    """The models the decision may pick: the admin's decisions names that are
    also chat models the gateway can actually answer with. An upstream that
    only speaks System One (clef, laya) is not a chat candidate; a name that
    is both (a vLLM model registered as a decision upstream) is."""
    offered = list(cfg.get("allowed_models", [])) + list(cfg.get("upstreams", {}))
    out: list[str] = []
    for name in offered:
        resolved, _alias = registry.resolve_alias(name)
        if resolved in chat_models and resolved not in out:
            out.append(resolved)
    return out


# ---------------------------------------------------------------------------
# Conversation stickiness
# ---------------------------------------------------------------------------
#
# An agent's turns are the same conversation grown: turn N's request carries
# turn N-1's messages plus the reply and the tool results. Deciding from
# scratch every turn costs 0.2-0.7 s and can flip the answering model
# mid-conversation — the prompt cache is lost and tool-use behavior goes
# incoherent between turns. So the decision is made once, on the first turn
# that carries a user message, and remembered for the conversation.
#
# The key is a keyed hash of (api key id, decision model, candidate set,
# first user message text):
#   * first user message — the task. It is constant across the conversation's
#     turns, so every later turn finds the same key. A compacted conversation
#     (Claude Code rewrites the history into a summary) has a different first
#     message, so it decides fresh — correct, a compacted conversation is a
#     new conversation.
#   * decision model and candidate set — changing either orphans the old
#     decisions instead of serving a winner that is no longer a candidate.
#   * api key id — two keys never share a decision, matching the affinity
#     system's rule.
# The first user message is keyed, not the whole history, so the lookup is O(1)
# and a long conversation does not need its whole prefix re-hashed each turn.


def _sticky_key(api_key_id: int, decision_model: str, candidates: list[str], messages: list) -> Optional[str]:
    """The conversation-stickiness key for this request, or None when the
    conversation has no user message to key on (then decide fresh, uncache-
    able). Keyed with the server secret so a key cannot be forged from
    outside; nothing reversible is stored."""
    from backend.app.core.scheduler.affinity import _hash_key

    first_user = _first_user_message(messages)
    if first_user is None:
        return None
    candidates_hash = hashlib.blake2b(
        "\x00".join(sorted(candidates)).encode(), digest_size=16
    ).hexdigest()
    digest = hashlib.blake2b(
        f"{api_key_id}\x00{decision_model}\x00{candidates_hash}\x00{first_user}".encode(),
        key=_hash_key(),
        digest_size=32,
    ).hexdigest()
    return digest


def _first_user_message(messages: list) -> Optional[str]:
    """The text of the first user message, or None when the conversation has
    none (a request that is all system, or all tool results). This is the
    task the decision is made on; later turns carry it unchanged."""
    for msg in messages or []:
        role = getattr(msg, "role", None) if not isinstance(msg, dict) else msg.get("role")
        role_value = getattr(role, "value", role)
        if role_value != "user":
            continue
        content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        text = _content_text(content)
        if text and text.strip():
            return text
    return None


async def _cached_winner(key: str, candidates: list[str]) -> Optional[str]:
    """The remembered winner for a stickiness key, when it is still a
    candidate. None on a miss, a Redis outage, or a winner that is no longer
    offered (all mean "decide fresh")."""
    from backend.app.core import redis_client

    winner = await redis_client.get_auto_decision(key)
    if winner is not None and winner in candidates:
        return winner
    return None


async def _remember_winner(key: str, winner: str) -> None:
    """Remember a fresh decision for the conversation. Best-effort: a Redis
    outage costs stickiness, never correctness."""
    from backend.app.core import redis_client

    await redis_client.set_auto_decision(key, winner)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
#
# The decision model may see the conversation's images (the System One
# ``images`` extension), so an auto request about a screenshot is decided on
# the screenshot and not on its text alone. Up to MAX_IMAGES of the NEWEST
# images participate — the most recent is what "what should answer this" is
# about — each checked by images.normalize_images exactly as a /v1/systemone
# caller's images are. A decision backend that cannot take images (an
# upstream without ``images: true``, or letter scoring on a non-vision model)
# decides on the text alone rather than failing: the images are an enhancement
# to the decision, never a requirement for it.


def _collect_images(messages: list, limit: int) -> list[str]:
    """The conversation's images as base64 data URLs, newest first, capped at
    ``limit``. Only base64 images participate: a remote image URL is not
    fetched on the caller's behalf (the gateway's rule for /v1/systemone),
    and the decision model is shown what the caller already sent inline."""
    from backend.app.services.decisions.images import normalize_images

    out: list[str] = []
    for msg in reversed(messages or []):
        content = getattr(msg, "content", None) if not isinstance(msg, dict) else msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "image" and isinstance(block.get("source"), dict):
                    src = block["source"]
                    if src.get("type") == "base64" and src.get("data"):
                        media = src.get("media_type", "image/png")
                        out.append(f"data:{media};base64,{src['data']}")
            else:
                btype = getattr(block, "type", None)
                if btype == "image_base64":
                    data = getattr(block, "data", None)
                    media = getattr(block, "media_type", "image/png")
                    if data:
                        out.append(f"data:{media};base64,{data}")
        if len(out) >= limit:
            break
    if not out:
        return []
    try:
        return normalize_images(out[:limit])
    except Exception as e:  # ImageError and anything else: decide on text.
        logger.warning("auto_decision_images_unusable", error=str(e)[:160])
        return []


async def decide_auto_model(
    db: AsyncSession,
    *,
    user,
    api_key,
    request,
    messages: list,
    system: Any = None,
    cfg: Optional[dict] = None,
    endpoint: str = "/anthropic/v1/messages",
) -> AutoDecision:
    """Decide which model answers an ``auto`` request.

    Runs the full decisions operational shape for the decision leg — enabled
    gate, candidate allow-list, availability, quota + RPM before any GPU
    work, the audited ``requests`` row, DLP on the state, fallbacks, metrics
    and the decision's own response row — and returns the winning model.
    Raises AutoModelError for anything the caller should see; the route maps
    it to an Anthropic-shaped error.
    """
    from backend.app.api.voice_api import _check_quota
    from backend.app.services import systemone_dlp

    # Deferred: api.model_availability pulls in the api package, which
    # imports this module's route (circular). See _prepare below.
    from backend.app.api.model_availability import AVAILABLE, model_availability

    cfg = cfg if cfg is not None else await get_decisions_config(db)
    if not cfg.get("enabled"):
        # 404, not 503: a client that retries 5xx should not retry a feature
        # that is off (the decisions API's own convention).
        raise AutoModelError(404, "Auto mode is not enabled on this server")

    registry = get_registry()

    # Candidate models: the decisions names that are chat models too.
    chat_models = await _chat_model_names(registry)
    candidates = candidate_models(cfg, registry, chat_models)
    if not candidates:
        raise AutoModelError(
            404,
            "Auto mode has no candidate chat models on this server; "
            "list a chat model in the decisions settings (vLLM models or upstreams)",
        )
    if len(candidates) > MAX_OPTIONS:
        raise AutoModelError(
            404,
            f"Auto mode supports at most {MAX_OPTIONS} candidate models on this server "
            f"(letter scoring scores one letter per option); found {len(candidates)}",
        )
    if len(candidates) == 1:
        # One candidate: there is nothing to decide. A single-option choice
        # question is answered by compile_plan WITHOUT a model call (the
        # System One "nothing to decide" path), so the decision leg would
        # produce no answer at all. Skip the decision and use the only model.
        return AutoDecision(
            model=candidates[0],
            backend_name="auto_single_candidate",
            probability=1.0,
            decision_id=None,
        )

    # The decision model: the admin's auto_model, resolved like any decisions
    # name (an alias typed into the setting admits the model it points at).
    # Both sides are resolved, as the decisions API's allow-list check does:
    # an alias in allowed_models admits the model it points at.
    requested = cfg.get("auto_model") or cfg.get("default_model")
    name, _alias = registry.resolve_alias(requested)
    offered = {registry.resolve_alias(m)[0] for m in cfg.get("allowed_models", [])} | set(cfg.get("upstreams", {}))
    if name not in offered:
        # A hand-edited app_config row: refuse rather than silently answer
        # with a different model (the decisions API's rule).
        raise AutoModelError(
            404, f"The auto decision model '{requested}' is not offered on this server"
        )

    # Conversation stickiness: an agent's later turns carry the same first
    # user message, so they reuse the first turn's decision instead of
    # re-deciding (and possibly flipping the answering model mid-conversation).
    # A miss decides fresh below; the fresh winner is remembered at the end.
    sticky_key = _sticky_key(api_key.id, name, candidates, messages)
    if sticky_key is not None:
        remembered = await _cached_winner(sticky_key, candidates)
        if remembered is not None:
            logger.info(
                "auto_decision_reused", endpoint=endpoint, model=name, winner=remembered,
                model_requested=requested, candidates=len(candidates),
            )
            return AutoDecision(
                model=remembered,
                backend_name="auto_sticky",
                probability=None,
                decision_id=None,
                extras={"reused": True},
            )

    state_text = render_conversation(messages, system)
    state_text, truncated = _truncate_front(state_text, int(cfg.get("max_state_chars", MAX_STATE_CHARS)))
    if not state_text.strip():
        raise AutoModelError(400, "The conversation has no text for the decision model to read")

    # The conversation's images, shown to the decision model when it can take
    # them (an upstream with ``images: true``, or letter scoring on a vision
    # replica). When it cannot, _prepare drops them and the decision runs on
    # the text alone. Collected before the DLP step so the audit row can count
    # the media the DLP does not scan.
    from backend.app.services.decisions.images import MAX_IMAGES
    images = _collect_images(messages, MAX_IMAGES)

    # DLP on the caller's own text, under the site's policy (Admin -> DLP),
    # exactly as /v1/systemone screens its state. No Block/Redact severity on
    # -> no scan; a scanner outage fails open. Images cannot be scanned; the
    # count that goes unscanned is recorded in the audit row, as /v1/systemone
    # records its dlp_unscanned_media.
    dlp_on = await systemone_dlp.dlp_enabled(db)
    dlp_text = systemone_dlp.decision_text(state_text, None) if dlp_on else ""
    dlp_unscanned_media = len(images) if dlp_on and images else 0
    dlp_meta: dict | None = None
    screening = await systemone_dlp.screen(db, dlp_text) if dlp_on else None
    if screening is not None and screening.block is not None:
        raise AutoModelError(
            422,
            "Your conversation was blocked by the site's data-loss prevention policy "
            f"({', '.join(screening.block.categories)})",
        )
    if screening is not None and screening.redactions:
        state_text = systemone_dlp.redact_json_content(state_text, screening.redactions)
        dlp_meta = {"action": "redacted", "categories": screening.categories}

    # The decision question: one choice over the candidates.
    questions = {
        QUESTION_ID: {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "criteria": {m: OPTION_DESCRIPTION for m in candidates},
        }
    }
    body = {"state": state_text, "questions": questions}

    # Audit capture: the caller's ORIGINAL conversation (before any DLP
    # redaction), under the same policy as /v1/systemone. Built only when a
    # row is written.
    audit_record = systemone_audit.LazyRecord("decisions_auto", body)

    request_started = time.perf_counter()
    fallback: dict | None = None
    try:
        target = await _prepare(name, cfg=cfg, wire_body=body, registry=registry, db=db, images=images)
    except _Unavailable as unavailable:
        target = await _prepare_fallback(name, cfg=cfg, wire_body=body, registry=registry, db=db,
                                         images=images)
        if target is None:
            raise AutoModelError(unavailable.status_code, unavailable.detail, unavailable.headers) from None
        fallback = {"requested": name, "reason": unavailable.reason}

    # Quota + RPM BEFORE any GPU work, like every endpoint that dispatches
    # outside InferenceService (voice, moderations, /v1/systemone).
    await _check_quota(db, user, api_key)

    async def attempt(target):
        """One decision model's try: its audit row, the call, and the failure
        bookkeeping. Returns (row, answered, outcome, started)."""
        model, backend = target.model, target.backend
        dreq = target.plan.decision_request if target.plan else None
        db_request = await crud.create_request(
            db=db,
            user_id=user.id,
            api_key_id=api_key.id,
            endpoint=endpoint,
            model=model,
            modality=Modality.CHAT,
            messages=await audit_record.get(),
            parameters={
                "backend": backend.name,
                "auto": True,
                "questions": 1,
                "types": ["choice"],
                "state_chars": len(state_text),
                "candidates": len(candidates),
                "model_requested": requested,
                **({"dlp_unscanned_media": dlp_unscanned_media} if dlp_unscanned_media else {}),
                **({"dlp": "redacted"} if dlp_meta else {}),
                **({"fallback_from": fallback["requested"], "fallback_reason": fallback["reason"]} if fallback else {}),
            },
            client_ip=request.client.host if request.client else None,
            user_agent=request.headers.get("user-agent"),
        )
        # Commit the audit row BEFORE dialing out (the 2.9.81 deadlock order).
        await crud.update_request_started(db, db_request.id, target.monitor_id)
        await db.commit()

        started = time.perf_counter()
        try:
            if target.upstream is not None:
                answered = await backend.answer(
                    target.upstream, body["state"], body["questions"],
                    concurrency=cfg["backend_concurrency"],
                    images=images if target.takes_images else None,
                )
                outcome = None
            elif dreq is None:
                answered, outcome = None, DecisionOutcome(results=[], usage=None, backend_id=None, backend_name=None)
            else:
                answered = None
                outcome = await backend.decide(
                    dreq, model, fanout=cfg["fanout"], backend_concurrency=cfg["backend_concurrency"],
                )
        except SystemOneValidationError as e:
            await _record_failure(db, db_request.id, e.audit_message, "422")
            raise AutoModelError(422, _first_msg(e.detail)) from None
        except DecisionBackendError as e:
            await _record_failure(db, db_request.id, str(e), str(e.status_code))
            logger.warning(
                "auto_decision_failed", model=model, backend=backend.name, status=e.status_code,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            if target.monitor_id is not None and e.status_code in (500, 502, 504):
                await _report(registry.report_live_failure, target.monitor_id)
            raise _AttemptFailed(e.status_code, str(e)) from e
        except Exception as e:
            logger.error("auto_decision_crashed", model=model, error_type=type(e).__name__)
            await _record_failure(db, db_request.id, f"internal error: {type(e).__name__}", "500")
            raise _AttemptFailed(500, "auto decision failed") from None
        if target.monitor_id is not None:
            await _report(registry.report_live_success, target.monitor_id)
        return db_request, answered, outcome, started

    try:
        db_request, answered, outcome, started = await attempt(target)
    except _AttemptFailed as failed:
        # The decision model failed. If an alternative is configured and can
        # take the request, it answers; its row is separate from the failed
        # one, so each model's record stays true.
        alternative = await _prepare_fallback(name, cfg=cfg, wire_body=body, registry=registry, db=db,
                                              images=images) \
            if failed.retryable and fallback is None else None
        if alternative is None:
            raise AutoModelError(failed.status_code, failed.detail) from None
        fallback = {"requested": name, "reason": failed.detail[:160]}
        target = alternative
        try:
            db_request, answered, outcome, started = await attempt(target)
        except _AttemptFailed as failed_again:
            raise AutoModelError(failed_again.status_code, failed_again.detail) from None

    model, backend = target.model, target.backend
    if fallback:
        logger.warning("auto_decision_fallback", requested=fallback["requested"], answered_by=model,
                       reason=fallback["reason"])

    # The winning model: the answer's option key, alias-resolved like any
    # catalog name so an alias in the candidate list resolves to its target.
    winner = _winner(model, answered, outcome, candidates, registry)
    if winner is None:
        await _record_failure(db, db_request.id, "decision returned no usable answer", "502")
        raise AutoModelError(502, "The decision model returned no usable answer")

    latency_ms = int((time.perf_counter() - request_started) * 1000)
    try:
        payload, token_cost, counts = await _complete(
            db, db_request.id, user.id, outcome, answered,
            model=model, winner=winner, backend_name=backend.name,
            monitor_id=target.monitor_id, fallback=fallback, dlp_meta=dlp_meta,
            truncated=truncated, latency_ms=latency_ms,
        )
    except Exception as e:
        logger.error("auto_decision_completion_failed", model=model, error_type=type(e).__name__)
        await _record_failure(db, db_request.id, f"internal error: {type(e).__name__}", "500")
        raise AutoModelError(500, "auto decision failed") from None

    try:
        await crud.incr_quota_redis(user.id, token_cost)
    except Exception:
        logger.warning("auto_decision_quota_redis_failed", user_id=user.id)
    if dlp_on:
        await systemone_dlp.queue_alert(db, db_request.id, dlp_text)

    logger.info(
        "auto_decision_request", endpoint=endpoint, model=model, winner=winner,
        model_requested=requested, backend=backend.name,
        backend_id=counts["backend_id"], prompt_tokens=counts["prompt"],
        scoring_tokens=counts["scoring"], cached_tokens=counts["cached"],
        charged_tokens=token_cost, latency_ms=latency_ms,
    )
    # Remember the winner for this conversation's later turns (stickiness).
    # Best-effort: a Redis outage costs stickiness, never the answer.
    if sticky_key is not None:
        await _remember_winner(sticky_key, winner)
    return AutoDecision(
        model=winner,
        backend_name=backend.name,
        probability=counts["probability"],
        fallback=fallback,
        decision_id=str(db_request.id),
        truncated=truncated,
        extras={"upstream_model": answered.upstream_model} if answered is not None else {},
    )


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------


async def _chat_model_names(registry) -> set[str]:
    """Catalog names of every chat model a healthy backend serves (the same
    modality filter /v1/models applies), so a candidate is a model the
    gateway can actually answer a chat request with."""
    from backend.app.api.models_api import is_catalog_model

    names: set[str] = set()
    for backend in await registry.get_healthy_backends():
        for model in await registry.get_backend_models(backend.id):
            if is_catalog_model(model):
                names.add(model.name)
    return names


class _Unavailable(Exception):
    """The model cannot take a request right now (known before any work)."""

    def __init__(self, status_code: int, detail: str, headers: Optional[dict] = None, reason: str = "unavailable"):
        super().__init__(detail)
        self.status_code, self.detail, self.headers, self.reason = status_code, detail, headers, reason


class _AttemptFailed(Exception):
    """A model was tried and failed; the route answers its status/detail."""

    def __init__(self, status_code: int, detail: str, retryable: bool = False):
        super().__init__(detail)
        self.status_code, self.detail, self.retryable = status_code, detail, retryable


@dataclass
class _Target:
    name: str
    model: str
    backend: Any
    upstream: Any = None
    plan: Any = None
    monitor_id: Optional[int] = None
    # Whether this target can be shown the conversation's images. An upstream
    # only when it is configured ``images: true``; letter scoring only when a
    # vision-capable replica serves the decision model (checked in _prepare).
    # False means the decision runs on the text alone — images enhance the
    # decision, they never gate it.
    takes_images: bool = False


async def _prepare(name: str, *, cfg, wire_body, registry, db, images: Optional[list[str]] = None) -> _Target:
    """Check that ``name`` can answer the decision request and return how to
    call it. Raises AutoModelError(422) when the request itself is the
    problem for this model, and _Unavailable when the model is down.

    ``images`` (already-normalized data URLs) is shown to the decision model
    when it can take them; when it cannot, the decision runs on the text
    alone rather than failing — see ``takes_images`` on the target."""
    # Deferred: api.model_availability pulls in the api package, which
    # imports this module's route (circular).
    from backend.app.api.model_availability import AVAILABLE, model_availability, openai_error
    from backend.app.services.decisions.images import MAX_IMAGES

    images = images or []
    upstream = cfg["upstreams"].get(name)
    if upstream is not None:
        try:
            monitor_id, problem = await registry.decision_server_state(upstream.url, db)
        except Exception as e:
            logger.warning("auto_decision_server_lookup_failed", model=name, error_type=type(e).__name__)
            monitor_id, problem = None, None
        if problem:
            raise _Unavailable(503, f"decision model '{name}' is unavailable ({problem})",
                               {"Retry-After": "15"}, reason=problem)
        # An upstream that does not accept the images extension would answer
        # about the text alone with nothing to say the image went unseen; the
        # decision still runs, on the text.
        takes_images = bool(images) and bool(getattr(upstream, "images", False))
        return _Target(name=name, model=name, backend=get_upstream_backend(), upstream=upstream,
                       monitor_id=monitor_id, takes_images=takes_images)

    model, _alias = registry.resolve_alias(name)
    allowed = {registry.resolve_alias(m)[0] for m in cfg["allowed_models"]}
    if model not in allowed:
        raise AutoModelError(404, f"The auto decision model '{name}' is not offered on this server")
    wire = wire_body
    if images:
        # Letter scoring shows the images to the model only through a vision
        # replica; without one it decides on the text (takes_images stays
        # False and the images are dropped from the wire body).
        wire = {**wire_body, "images": images[:MAX_IMAGES]}
    try:
        plan = compile_plan(validate_wire(wire), cfg["permutations"])
    except SystemOneValidationError as e:
        raise AutoModelError(422, _first_msg(e.detail)) from None
    availability = await model_availability(registry, model)
    if availability != AVAILABLE:
        code, detail, headers = openai_error(model, availability)
        raise _Unavailable(code, detail["error"]["message"], headers, reason="no healthy replica")
    takes_images = False
    if images:
        try:
            from backend.app.db.models import BackendEngine
            vision = await registry.pick_available_backend(
                model, engine=BackendEngine.VLLM, multimodal=True
            )
            takes_images = vision is not None
        except Exception as e:
            logger.warning("auto_decision_vision_check_failed", model=name, error_type=type(e).__name__)
            takes_images = False
    if not takes_images and images:
        # Drop the images from the plan so letter scoring does not try to
        # show them to a non-vision replica; the decision runs on the text.
        wire = {k: v for k, v in wire_body.items() if k != "images"}
        try:
            plan = compile_plan(validate_wire(wire), cfg["permutations"])
        except SystemOneValidationError as e:
            raise AutoModelError(422, _first_msg(e.detail)) from None
    return _Target(name=name, model=model, backend=get_decision_backend(), plan=plan,
                   takes_images=takes_images)


async def _prepare_fallback(name: str, *, cfg, wire_body, registry, db,
                            images: Optional[list[str]] = None) -> Optional[_Target]:
    """The configured alternative for ``name``, ready to call, or None when
    there is none or it cannot take the request either."""
    fallbacks = cfg.get("fallbacks", {})
    alternative = fallbacks.get(name) or fallbacks.get(registry.resolve_alias(name)[0])
    if not alternative:
        return None
    try:
        return await _prepare(alternative, cfg=cfg, wire_body=wire_body, registry=registry, db=db,
                              images=images)
    except (AutoModelError, _Unavailable):
        return None
    except Exception as e:
        logger.warning("auto_decision_fallback_unusable", model=alternative, error_type=type(e).__name__)
        return None


def _winner(model: str, answered, outcome, candidates: list[str], registry) -> Optional[str]:
    """The winning candidate from the decision's answer. ``answered`` is an
    upstream reply; ``outcome`` is a letter-scoring outcome. Returns the
    alias-resolved catalog name, or None when nothing usable came back."""
    if answered is not None:
        answer = (answered.answers or {}).get(QUESTION_ID) or {}
        choice = answer.get("choice")
    elif outcome is not None and outcome.results:
        choice = outcome.results[0].answer
    else:
        return None
    if not isinstance(choice, str) or choice not in candidates:
        return None
    resolved, _alias = registry.resolve_alias(choice)
    return resolved


async def _complete(db, row_id, user_id, outcome, answered, *, model, winner, backend_name,
                    monitor_id=None, fallback=None, dlp_meta=None, truncated=False, latency_ms=0):
    """Build the decision's response and record the completed request + quota
    in one transaction. Returns (payload, tokens charged, counts)."""
    from backend.app.services.decisions.systemone import choice_confidence

    if answered is not None:
        # An upstream reports its own token counts; charge what it says it read.
        prompt_tokens, scoring_tokens, cached_tokens = answered.input_tokens, answered.output_tokens, 0
        backend_id, backend_calls, incomplete = monitor_id, 1, 0
        answer = (answered.answers or {}).get(QUESTION_ID) or {}
        probability = answer.get("confidence")
        probability = float(probability) if isinstance(probability, (int, float)) else None
        payload = {
            "model": model,
            "answers": {QUESTION_ID: answer},
            "usage": {"input_tokens": prompt_tokens, "output_tokens": scoring_tokens},
            "metadata": {
                "score_semantics": SCORE_SEMANTICS_UPSTREAM,
                "backend": backend_name,
                "upstream_model": answered.upstream_model,
                "winner": winner,
                **answered.extras,
            },
        }
    else:
        usage = outcome.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        scoring_tokens = usage.scoring_tokens if usage else 0
        cached_tokens = (usage.cached_tokens or 0) if usage else 0
        backend_id, backend_calls = outcome.backend_id, (usage.backend_calls if usage else 0)
        incomplete = sum(1 for r in outcome.results if not r.complete)
        result = outcome.results[0] if outcome.results else None
        probability = float(result.likelihood) if result and result.likelihood is not None else None
        payload = {
            "model": model,
            "answers": {QUESTION_ID: {"type": "choice", "choice": result.answer if result else None,
                                      "probabilities": dict(result.likelihoods) if result else {},
                                      "confidence": choice_confidence(list(result.likelihoods.values())) if result else 0.0}},
            "usage": {"input_tokens": prompt_tokens, "output_tokens": scoring_tokens},
            "metadata": {
                "score_semantics": "normalized_label_likelihood",
                "backend": backend_name,
                "winner": winner,
                "label_mass": result.label_mass if result else None,
                "complete": result.complete if result else None,
            },
        }
    token_cost = max(0, prompt_tokens - cached_tokens) + scoring_tokens
    if fallback:
        payload.setdefault("metadata", {})["fallback"] = dict(fallback)
    if dlp_meta:
        payload.setdefault("metadata", {})["dlp"] = dlp_meta
    if truncated:
        payload.setdefault("metadata", {})["truncated"] = True

    await crud.update_request_completed(
        db, row_id,
        prompt_tokens=prompt_tokens,
        completion_tokens=scoring_tokens,
        tokens_estimated=False,
        backend_id=backend_id,
    )
    await crud.update_quota_usage(db, user_id, token_cost)
    await crud.create_response(db, row_id, content=systemone_audit.response_text(payload), finish_reason="stop")
    await db.commit()
    counts = {"prompt": prompt_tokens, "scoring": scoring_tokens, "cached": cached_tokens,
              "backend_id": backend_id, "backend_calls": backend_calls, "incomplete": incomplete,
              "probability": probability, "latency_ms": latency_ms}
    return payload, token_cost, counts


async def _report(report, backend_id: int) -> None:
    """Tell the registry how a live request to a monitored server went. Never
    lets bookkeeping fail the request."""
    try:
        await report(backend_id)
    except Exception:
        logger.warning("auto_decision_circuit_report_failed", backend_id=backend_id)


async def _record_failure(db: AsyncSession, request_id: int, message: str, code: str) -> None:
    """Mark the audit row failed. Never masks the error being reported."""
    try:
        await db.rollback()
        await crud.update_request_failed(db, request_id, message, error_code=code)
        await db.commit()
    except Exception:
        logger.exception("auto_decision_failure_record_failed", request_id=request_id)


def _first_msg(detail: list) -> str:
    try:
        return str(detail[0].get("msg", "invalid request"))
    except (IndexError, AttributeError, TypeError):
        return "invalid request"