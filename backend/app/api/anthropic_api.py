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
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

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
from backend.app.api.token_count import count_request_tokens
from backend.app.core.canonical_schemas import CanonicalChatRequest
from backend.app.core.telemetry.registry import get_registry
from backend.app.core.translators.anthropic_in import AnthropicInTranslator
from backend.app.db.models import ApiKey, User
from backend.app.db.session import get_async_db
from backend.app.logging_config import bind_request_context, get_logger
from backend.app.services.dlp_enforcement import DlpBlockedError
from backend.app.services.inference import InferenceService

logger = get_logger(__name__)
router = APIRouter(tags=["anthropic"])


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

    # Generate Anthropic-style request ID
    request_id = f"msg_{uuid.uuid4().hex[:24]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    canonical = await _read_request(request)
    canonical.request_id = request_id
    canonical.user_id = user.id
    canonical.api_key_id = api_key.id
    model = canonical.model  # as the client wrote it

    # Early model validation — reject unknown models before queuing
    unavailable = await _find_model(get_registry(), canonical)
    if unavailable:
        return unavailable

    # Create inference service
    service = InferenceService(db)

    # Inline DLP prompt gate (before the stream branch so a block returns a
    # clean 422 rather than a broken SSE stream). No-op unless blocking or
    # redacting is on.
    try:
        await service.enforce_prompt_dlp(
            canonical, user, api_key, request, endpoint="/v1/messages"
        )
    except DlpBlockedError as e:
        return _dlp_blocked(e)

    # Handle streaming vs non-streaming
    if canonical.stream:
        # Check before the 200 goes out: the generator runs too late for a 429.
        await service._check_quota(user, api_key, model=canonical.model)
        return StreamingResponse(
            _stream_anthropic_events(
                service.stream_chat_completion(canonical, user, api_key, request, skip_quota_check=True),
                request_id,
                model,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": request_id,
            },
        )
    else:
        try:
            response = await service.chat_completion(canonical, user, api_key, request)
        except DlpBlockedError as e:
            return _dlp_blocked(e)
        return AnthropicInTranslator.format_response(response, model)


@router.post("/anthropic/v1/messages/count_tokens")
@router.post("/v1/messages/count_tokens")
async def count_tokens(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Count the input tokens of a Messages request without answering it.

    A vLLM server counts itself, with the chat template, tools and images. For
    models on Ollama the number is an estimate.
    """
    user, api_key = auth
    bind_request_context(user_id=user.id)

    canonical = await _read_request(request)
    registry = get_registry()
    unavailable = await _find_model(registry, canonical)
    if unavailable:
        return unavailable

    count, _, _ = await count_request_tokens(canonical, registry, db, user, api_key)
    return {"input_tokens": count}


async def _read_request(request: Request) -> CanonicalChatRequest:
    """The request in canonical format."""
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )
    try:
        return AnthropicInTranslator.translate_messages_request(body)
    except Exception as e:
        logger.warning("anthropic_translation_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )


async def _find_model(registry: Any, canonical: CanonicalChatRequest) -> Optional[JSONResponse]:
    """Replace an alias by the model's own name. If no server has the model
    right now, return the error to answer with."""
    asked = canonical.model
    canonical.model, _ = registry.resolve_alias(asked)
    availability = await model_availability(registry, canonical.model)
    if availability == AVAILABLE:
        return None
    logger.warning(
        "anthropic_model_unavailable",
        model=canonical.model,
        raw_model=asked,
        availability=availability,
    )
    down = availability == UNAVAILABLE
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE if down else status.HTTP_404_NOT_FOUND,
        content={
            "type": "error",
            "error": {
                "type": "overloaded_error" if down else "not_found_error",
                "message": unavailable_message(canonical.model, availability),
            },
        },
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)} if down else None,
    )


def _dlp_blocked(e: DlpBlockedError) -> JSONResponse:
    """The answer to a blocked request, in the shape Anthropic's clients read."""
    return JSONResponse(
        status_code=422,
        content={
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": e.client_message(),
                "code": "dlp_blocked",
                "severity": e.severity,
                "categories": e.categories,
            },
        },
    )


def _stream_error(error: Dict[str, Any]) -> Dict[str, Any]:
    """The error event of our own chat stream, as Anthropic's clients read it."""
    code = error.get("code") or 502
    if code == 429:
        kind = "rate_limit_error"
    elif code == 503:
        kind = "overloaded_error"
    else:
        kind = "invalid_request_error" if 400 <= code < 500 else "api_error"
    return {"type": "error", "error": {"type": kind, "message": error.get("message") or "backend error"}}


class _ContentBlocks:
    """Anthropic's numbered content blocks from OpenAI's deltas: each one ends
    before the next one starts.

    The pieces of a tool call come one after the other: text in the middle of a
    call waits (``whole_tool_calls``), and no model server is known to mix two
    calls. A late piece still goes to its own call's block, by number, and
    Anthropic's client accepts it there.
    """

    def __init__(self) -> None:
        self._count = 0
        self._open: Any = None             # "thinking", "text" or a tool call's index
        self._calls: Dict[Any, int] = {}   # the block of each tool call

    def thinking(self, text: str) -> List[str]:
        return self._start("thinking", {"type": "thinking", "thinking": ""}) + [
            self._event("content_block_delta", delta={"type": "thinking_delta", "thinking": text})]

    def text(self, text: str) -> List[str]:
        return self._start("text", {"type": "text", "text": ""}) + [
            self._event("content_block_delta", delta={"type": "text_delta", "text": text})]

    def tool_call(self, piece: Dict[str, Any]) -> List[str]:
        call = piece.get("index") or 0
        function = piece.get("function") or {}
        events = []
        if call not in self._calls:
            events = self._start(call, {
                "type": "tool_use",
                "id": piece.get("id") or f"toolu_{call}",
                "name": function.get("name") or "",
                "input": {},
            })
            self._calls[call] = self._count - 1
        if function.get("arguments"):
            events.append(self._event(
                "content_block_delta", self._calls[call],
                delta={"type": "input_json_delta", "partial_json": function["arguments"]},
            ))
        return events

    def end(self) -> List[str]:
        if self._open is None:
            return []
        self._open = None
        return [self._event("content_block_stop")]

    def _start(self, kind: Any, block: Dict[str, Any]) -> List[str]:
        if kind == self._open:
            return []
        events = self.end()
        self._open = kind
        self._count += 1
        return events + [self._event("content_block_start", content_block=block)]

    def _event(self, name: str, index: Optional[int] = None, **more: Any) -> str:
        index = self._count - 1 if index is None else index
        return AnthropicInTranslator.format_stream_event(name, {"type": name, "index": index, **more})


async def _stream_anthropic_events(
    openai_stream: AsyncIterator[bytes],
    request_id: str,
    model: str,
) -> AsyncIterator[str]:
    """Convert OpenAI SSE stream to Anthropic SSE stream.

    Takes the OpenAI-format SSE byte stream from InferenceService and
    re-emits it as Anthropic Messages API streaming events.

    A block starts only when there is something to put in it, so an answer
    can consist of tool calls alone.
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
    blocks = _ContentBlocks()
    finished = False

    async for chunk_bytes in openai_stream:
        # After message_stop or an error, keep consuming the inner stream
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

            # The request failed, before or during the answer. Anthropic's
            # streams end with this event then, without a message_stop.
            if data.get("error"):
                yield fmt("error", _stream_error(data["error"]))
                finished = True
                break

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

            if reasoning_content:
                for event in blocks.thinking(reasoning_content):
                    yield event

            if content:
                output_tokens += 1  # Approximate token count
                for event in blocks.text(content):
                    yield event

            for piece in tool_calls or ():
                for event in blocks.tool_call(piece):
                    yield event

            if finish_reason:
                stop_reason = AnthropicInTranslator._map_finish_reason(finish_reason)

                for event in blocks.end():
                    yield event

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
        for event in blocks.end():
            yield event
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
    """Serve model list at the Anthropic base path for CoWork compatibility."""
    from backend.app.api.models_api import list_models
    models = await list_models(request=request, db=db, auth=auth)
    for model in getattr(models, "data", ()):
        model.type = "model"  # what this field says in Anthropic's list
    return models
