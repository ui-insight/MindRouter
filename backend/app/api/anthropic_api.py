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
from typing import Any, AsyncIterator, Dict, List, Tuple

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
        return JSONResponse(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
                if _unavailable
                else status.HTTP_404_NOT_FOUND
            ),
            content={
                "type": "error",
                "error": {
                    "type": "overloaded_error" if _unavailable else "not_found_error",
                    "message": unavailable_message(canonical.model, _availability),
                },
            },
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)} if _unavailable else None,
        )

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
    """Anthropic's numbered content blocks, one open at a time, from OpenAI's deltas.

    A block must end before the next one starts, but OpenAI's format lets the
    pieces of several tool calls alternate. So while the arguments of a call are
    incomplete, everything that is not part of it waits. Model servers send one
    call after the other, so normally nothing does.

    A block's ``kind`` is "thinking", "text" or the index of a tool call.
    """

    def __init__(self) -> None:
        self._index = -1
        self._open: Any = None
        self._arguments = ""          # of the open tool call
        self._ended: set = set()      # tool calls whose block has ended
        self._waiting: List[tuple] = []

    def add(self, kind: Any, data: Any) -> List[str]:
        """The events for a piece of text or thinking, or of a tool call."""
        self._waiting.append((kind, data))
        return self._emit_waiting()

    def end(self) -> List[str]:
        """The events at the end of the answer: nothing waits any longer."""
        events = self._stop()
        while self._waiting:
            events += self._emit_waiting() + self._stop()
        return events

    def _emit_waiting(self) -> List[str]:
        events: List[str] = []
        i = 0
        while i < len(self._waiting):
            if self._waiting[i][0] == self._open or not self._incomplete():
                events += self._emit(*self._waiting.pop(i))
                i = 0
            else:
                i += 1
        return events

    def _incomplete(self) -> bool:
        if not isinstance(self._open, int):
            return False
        if not self._arguments.rstrip().endswith("}"):
            return True
        try:
            json.loads(self._arguments, strict=False)
            return False
        except json.JSONDecodeError:
            return True

    def _emit(self, kind: Any, data: Any) -> List[str]:
        events: List[str] = []
        if kind == "thinking":
            block = {"type": "thinking", "thinking": ""}
            delta = {"type": "thinking_delta", "thinking": data}
        elif kind == "text":
            block = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": data}
        else:
            function = data.get("function") or {}
            if kind in self._ended and not function.get("name"):
                return []   # its arguments were complete
            block = {
                "type": "tool_use",
                "id": data.get("id") or f"toolu_{kind}",
                "name": function.get("name") or "",
                "input": {},
            }
            arguments = function.get("arguments") or ""
            delta = {"type": "input_json_delta", "partial_json": arguments} if arguments else None

        if kind != self._open:
            events += self._stop()
            self._index += 1
            self._open = kind
            events.append(self._event("content_block_start", content_block=block))
        if delta:
            if isinstance(kind, int):
                self._arguments += arguments
            events.append(self._event("content_block_delta", delta=delta))
        return events

    def _stop(self) -> List[str]:
        if self._open is None:
            return []
        if isinstance(self._open, int):
            self._ended.add(self._open)
        self._open, self._arguments = None, ""
        return [self._event("content_block_stop")]

    def _event(self, name: str, **more: Any) -> str:
        return AnthropicInTranslator.format_stream_event(name, {"type": name, "index": self._index, **more})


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
                for event in blocks.add("thinking", reasoning_content):
                    yield event

            if content:
                output_tokens += 1  # Approximate token count
                for event in blocks.add("text", content):
                    yield event

            for piece in tool_calls or ():
                for event in blocks.add(piece.get("index") or 0, piece):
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
