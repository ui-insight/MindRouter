############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# anthropic_api.py: Anthropic Messages API compatible endpoint
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Anthropic Messages API compatible endpoint."""

import json
import uuid
from typing import AsyncIterator, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.model_availability import (
    AVAILABLE,
    RETRY_AFTER_SECONDS,
    UNAVAILABLE,
    model_availability,
    unavailable_message,
)
from backend.app.api.auth import authenticate_request
from backend.app.core import claude_code_ids
from backend.app.core.telemetry.registry import get_registry
from backend.app.core.translators.anthropic_in import AnthropicInTranslator
from backend.app.db.models import ApiKey, User
from backend.app.db.session import get_async_db
from backend.app.logging_config import bind_request_context, get_logger
from backend.app.services.decisions import AUTO_MODEL_ID, decide_auto_model, get_decisions_config
from backend.app.services.decisions.auto import DECISION_HEADER
from backend.app.services.inference import (
    InferenceService,
    count_request_text_chars,
    prefilter_reasoning_history,
)
from backend.app.settings import get_settings

logger = get_logger(__name__)
router = APIRouter(tags=["anthropic"])


def _anthropic_error(status_code: int, error_type: str, message: str, headers: Optional[dict] = None):
    """An Anthropic-shaped error envelope (the shape /anthropic/v1/* uses)."""
    return JSONResponse(
        status_code=status_code,
        content={"type": "error", "error": {"type": error_type, "message": message}},
        headers=headers,
    )


@router.post("/anthropic/v1/messages")
@router.post("/v1/messages")
async def messages(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Anthropic Messages API compatible endpoint.

    Clients configure: base_url="https://mindrouter.example.edu/anthropic"

    Supports:
    - Streaming and non-streaming responses
    - Multi-turn conversations
    - Vision/multimodal inputs (base64 and URL)
    - System prompts (string and content block array)
    - Thinking/reasoning mode
    - Structured outputs via output_config
    """
    user, api_key = auth

    # Parse request body
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )

    # Generate Anthropic-style request ID
    request_id = f"msg_{uuid.uuid4().hex[:24]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    # Translate to canonical format
    try:
        canonical = AnthropicInTranslator.translate_messages_request(body)
        canonical.request_id = request_id
        canonical.user_id = user.id
        canonical.api_key_id = api_key.id
    except Exception as e:
        logger.warning("anthropic_translation_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )

    model = body.get("model", canonical.model)

    # Claude Code's picker lists every non-Claude model under a reversible
    # claude-router-<hex> id (core/claude_code_ids.py), so a request may name
    # that listed id instead of the real catalog name. Decode it back before
    # anything else reads the model: an id that does not re-encode to itself is
    # not trusted, and an unknown one falls through to the normal 404.
    if claude_code_ids.looks_listed(canonical.model):
        decoded = claude_code_ids.decode(canonical.model)
        if decoded is not None:
            canonical.model = decoded
            model = decoded

    # Auto mode: a decision model picks which catalog model answers the
    # conversation (services/decisions/auto.py). The decision leg runs with
    # the full decisions operational shape — enabled gate, candidates,
    # availability, quota, audit row, DLP, fallbacks — and its winner becomes
    # canonical.model for the normal inference path below.
    decision_meta: Optional[dict] = None
    if canonical.model == AUTO_MODEL_ID:
        try:
            decision = await decide_auto_model(
                db,
                user=user,
                api_key=api_key,
                request=request,
                messages=canonical.messages,
                system=body.get("system"),
                endpoint=request.url.path,
            )
        except Exception as e:
            from backend.app.services.decisions.auto import AutoModelError

            if not isinstance(e, AutoModelError):
                raise
            logger.warning(
                "anthropic_auto_mode_refused",
                status_code=e.status_code, error_type=type(e).__name__,
            )
            _type = (
                "not_found_error" if e.status_code == 404
                else "invalid_request_error" if e.status_code in (400, 422)
                else "overloaded_error" if e.status_code == 503
                else "api_error"
            )
            return _anthropic_error(e.status_code, _type, e.detail, e.headers)
        canonical.model = decision.model
        model = decision.model
        decision_meta = {
            "model": decision.model,
            "backend": decision.backend_name,
            "probability": decision.probability,
            **({"fallback": decision.fallback} if decision.fallback else {}),
            **({"truncated": True} if decision.truncated else {}),
            **decision.extras,
        }

    # Early model validation — reject unknown models before queuing
    registry = get_registry()
    canonical.model, _ = registry.resolve_alias(canonical.model)
    _availability = await model_availability(registry, canonical.model)
    if _availability != AVAILABLE:
        logger.warning(
            "anthropic_model_unavailable",
            model=canonical.model,
            raw_model=body.get("model"),
            availability=_availability,
        )
        _unavailable = _availability == UNAVAILABLE
        return _anthropic_error(
            status.HTTP_503_SERVICE_UNAVAILABLE if _unavailable else status.HTTP_404_NOT_FOUND,
            "overloaded_error" if _unavailable else "not_found_error",
            unavailable_message(canonical.model, _availability),
            {"Retry-After": str(RETRY_AFTER_SECONDS)} if _unavailable else None,
        )

    # Create inference service
    service = InferenceService(db)

    # The decision header: which model auto mode picked, and how sure it was.
    # Streaming carries no new SSE events (message_start.model already names
    # the winner); this header and the audit row carry the decision.
    decision_headers = (
        {DECISION_HEADER: _decision_header_value(decision_meta)} if decision_meta else {}
    )

    # Handle streaming vs non-streaming
    if canonical.stream:
        return StreamingResponse(
            _stream_anthropic_events(
                service.stream_chat_completion(canonical, user, api_key, request),
                request_id,
                model,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": request_id,
                **decision_headers,
            },
        )
    else:
        response = await service.chat_completion(canonical, user, api_key, request)
        body = AnthropicInTranslator.format_response(response, model)
        if decision_headers:
            return JSONResponse(content=body, headers=decision_headers)
        return body


@router.post("/anthropic/v1/messages/count_tokens")
@router.post("/v1/messages/count_tokens")
async def count_tokens(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Anthropic token-counting endpoint: ``{"input_tokens": N}``, no generation.

    Counts the exact tokens a ``/v1/messages`` request would send for the named
    model (chat template and tools applied through the backend's tokenizer,
    tiktoken estimate otherwise). ``model: "auto"`` is counted against the
    configured auto decision model — a representative candidate the caller
    could be routed to — since the winner is not known until generation.

    Admission control mirrors ``/tokenize``: the RPM limit applies (this can
    round-trip the backend tokenizer) and an input too large to count cheaply
    is a 413. No token-cost quota is debited — counting is not billed generation.
    """
    user, api_key = auth

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON body")

    # Translate to canonical format first (same validator as /v1/messages).
    try:
        canonical = AnthropicInTranslator.translate_messages_request(body)
    except Exception as e:
        logger.warning("anthropic_count_tokens_translation_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )

    registry = get_registry()

    # Claude Code's picker may name a reversible claude-router-<hex> id; decode
    # it exactly as /v1/messages does before the model is read.
    if claude_code_ids.looks_listed(canonical.model):
        decoded = claude_code_ids.decode(canonical.model)
        if decoded is not None:
            canonical.model = decoded

    # Auto mode: count against the decision model, a representative the caller
    # could be routed to. The winner is not known until generation, and a count
    # that flips per turn would be useless for budgeting. The enabled gate is
    # the messages path's: with auto mode off, "auto" is a 404 here too —
    # otherwise this endpoint would probe the decision model's availability on
    # servers that refuse auto requests.
    if canonical.model == AUTO_MODEL_ID:
        cfg = await get_decisions_config(db)
        if not cfg.get("enabled"):
            return _anthropic_error(
                status.HTTP_404_NOT_FOUND, "not_found_error",
                "Auto mode is not enabled on this server",
            )
        canonical.model = cfg.get("auto_model") or cfg.get("default_model")

    canonical.model, _ = registry.resolve_alias(canonical.model)

    _availability = await model_availability(registry, canonical.model)
    if _availability != AVAILABLE:
        _unavailable = _availability == UNAVAILABLE
        return _anthropic_error(
            status.HTTP_503_SERVICE_UNAVAILABLE if _unavailable else status.HTTP_404_NOT_FOUND,
            "overloaded_error" if _unavailable else "not_found_error",
            unavailable_message(canonical.model, _availability),
            {"Retry-After": str(RETRY_AFTER_SECONDS)} if _unavailable else None,
        )

    service = InferenceService(db)
    await service._check_quota(user, api_key)

    settings = get_settings()
    max_chars = getattr(settings, "tokenize_max_input_chars", 2_000_000)
    # Reasoning that can't be forwarded to this model doesn't count toward the
    # size gate (it is never sent).
    await prefilter_reasoning_history(canonical)
    if count_request_text_chars(canonical) > max_chars:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Input too large to tokenize",
        )

    backends = await registry.get_backends_with_model(canonical.model)
    if not backends:
        return _anthropic_error(
            status.HTTP_503_SERVICE_UNAVAILABLE, "overloaded_error",
            "No healthy backends available for this model",
        )

    count, _is_estimate = await service._count_input_tokens(canonical, backends[0])
    return {"input_tokens": count}


def _decision_header_value(decision_meta: dict) -> str:
    """``x-mindrouter-decision``: model=…; p=…; backend=… (probabilities to 2
    places; the full answer is in the audit row)."""
    parts = [f"model={decision_meta.get('model', '?')}"]
    probability = decision_meta.get("probability")
    if probability is not None:
        try:
            parts.append(f"p={float(probability):.2f}")
        except (TypeError, ValueError):
            pass
    backend = decision_meta.get("backend")
    if backend:
        parts.append(f"backend={backend}")
    return "; ".join(parts)


async def _stream_anthropic_events(
    openai_stream: AsyncIterator[bytes],
    request_id: str,
    model: str,
) -> AsyncIterator[str]:
    """Convert OpenAI SSE stream to Anthropic SSE stream.

    Takes the OpenAI-format SSE byte stream from InferenceService and
    re-emits it as Anthropic Messages API streaming events.

    Handles both text content and tool_use blocks. Text block emission is
    deferred until actual text content arrives, allowing tool-call-only
    responses to work correctly.
    """
    fmt = AnthropicInTranslator.format_stream_event

    # Emit message_start
    yield fmt("message_start", {
        "type": "message_start",
        "message": {
            "id": request_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })

    output_tokens = 0
    content_block_index = 0
    thinking_block_started = False
    text_block_started = False
    finished = False
    # Track active tool blocks: tool_call_index → content_block_index
    active_tool_blocks: dict = {}
    # Accumulate tool call argument fragments per tool call index
    tool_arg_buffers: dict = {}

    async for chunk_bytes in openai_stream:
        # After emitting message_stop, keep consuming the inner stream
        # so that stream_chat_completion() can run its cleanup code
        # (_complete_streaming_request). Without this, the inner generator
        # is abandoned and backend capacity is never released.
        if finished:
            continue

        chunk_str = chunk_bytes.decode("utf-8") if isinstance(chunk_bytes, bytes) else chunk_bytes

        # Process each SSE line
        for line in chunk_str.strip().split("\n"):
            line = line.strip()
            if not line.startswith("data: "):
                continue

            data_str = line[6:]  # Strip "data: " prefix

            if data_str == "[DONE]":
                continue

            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            # Extract delta content from OpenAI chunk
            choices = data.get("choices", [])
            if not choices:
                continue

            choice = choices[0]
            delta = choice.get("delta", {})
            content = delta.get("content")
            reasoning_content = delta.get("reasoning_content")
            tool_calls = delta.get("tool_calls")
            finish_reason = choice.get("finish_reason")

            # Handle reasoning/thinking content
            if reasoning_content:
                if not thinking_block_started:
                    yield fmt("content_block_start", {
                        "type": "content_block_start",
                        "index": content_block_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    })
                    thinking_block_started = True

                yield fmt("content_block_delta", {
                    "type": "content_block_delta",
                    "index": content_block_index,
                    "delta": {"type": "thinking_delta", "thinking": reasoning_content},
                })

            # Handle text content
            if content:
                if not text_block_started:
                    # Close thinking block if it was open
                    if thinking_block_started:
                        yield fmt("content_block_stop", {
                            "type": "content_block_stop",
                            "index": content_block_index,
                        })
                        content_block_index += 1
                        thinking_block_started = False

                    yield fmt("content_block_start", {
                        "type": "content_block_start",
                        "index": content_block_index,
                        "content_block": {"type": "text", "text": ""},
                    })
                    text_block_started = True

                output_tokens += 1  # Approximate token count
                yield fmt("content_block_delta", {
                    "type": "content_block_delta",
                    "index": content_block_index,
                    "delta": {"type": "text_delta", "text": content},
                })

            # Handle tool calls
            if tool_calls:
                for tc_delta in tool_calls:
                    tc_index = tc_delta.get("index", 0)
                    tc_func = tc_delta.get("function", {})

                    if tc_index not in active_tool_blocks:
                        # New tool call — close text block if open
                        if text_block_started:
                            yield fmt("content_block_stop", {
                                "type": "content_block_stop",
                                "index": content_block_index,
                            })
                            content_block_index += 1
                            text_block_started = False

                        # Assign a content block index
                        active_tool_blocks[tc_index] = content_block_index
                        tool_arg_buffers[tc_index] = ""
                        content_block_index += 1

                        # Emit content_block_start for this tool_use
                        yield fmt("content_block_start", {
                            "type": "content_block_start",
                            "index": active_tool_blocks[tc_index],
                            "content_block": {
                                "type": "tool_use",
                                "id": tc_delta.get("id", f"toolu_{tc_index}"),
                                "name": tc_func.get("name", ""),
                                "input": {},
                            },
                        })

                    # Emit argument fragments as input_json_delta
                    args_fragment = tc_func.get("arguments", "")
                    if args_fragment:
                        tool_arg_buffers[tc_index] += args_fragment
                        yield fmt("content_block_delta", {
                            "type": "content_block_delta",
                            "index": active_tool_blocks[tc_index],
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args_fragment,
                            },
                        })

            if finish_reason:
                stop_reason = AnthropicInTranslator._map_finish_reason(finish_reason)

                # Close text block if still open
                if text_block_started:
                    yield fmt("content_block_stop", {
                        "type": "content_block_stop",
                        "index": content_block_index,
                    })

                # Close all open tool blocks
                for tc_idx in sorted(active_tool_blocks.keys()):
                    yield fmt("content_block_stop", {
                        "type": "content_block_stop",
                        "index": active_tool_blocks[tc_idx],
                    })

                # Emit message_delta with stop_reason and usage
                usage = data.get("usage", {})
                yield fmt("message_delta", {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": stop_reason,
                        "stop_sequence": None,
                    },
                    "usage": {
                        "output_tokens": usage.get("completion_tokens", output_tokens),
                    },
                })

                # Emit message_stop
                yield fmt("message_stop", {"type": "message_stop"})
                finished = True

    # If stream ends without explicit finish_reason, close gracefully
    if not finished:
        if text_block_started:
            yield fmt("content_block_stop", {
                "type": "content_block_stop",
                "index": content_block_index,
            })
        for tc_idx in sorted(active_tool_blocks.keys()):
            yield fmt("content_block_stop", {
                "type": "content_block_stop",
                "index": active_tool_blocks[tc_idx],
            })
        yield fmt("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        })
        yield fmt("message_stop", {"type": "message_stop"})


@router.get("/anthropic/v1/models")
async def anthropic_models(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Serve the model list at the Anthropic base path, in Anthropic's list
    shape ({data: [{id, type: "model", ...}]}), from the same catalog
    /v1/models serves. ``auto`` appears only when auto mode is available.
    Claude Code and Claude Desktop get the picker view: every non-Claude id is
    rewritten to claude-router-<hex> so their model pickers keep it.

    This must not call the /v1/models handler: that one returns a ready
    JSONResponse to Anthropic clients, not a model list."""
    from backend.app.api.models_api import anthropic_catalog

    return await anthropic_catalog(request, db)
