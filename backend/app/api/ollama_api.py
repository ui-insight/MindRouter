############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# ollama_api.py: Ollama-compatible API endpoints (/api/*)
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Ollama-compatible API endpoints."""

import uuid
from typing import Any, Dict, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.model_availability import (
    AVAILABLE,
    model_availability,
    openai_error,
)
from backend.app.api.auth import authenticate_request
from backend.app.core.translators import OllamaInTranslator
from backend.app.db.models import ApiKey, User
from backend.app.db.session import get_async_db
from backend.app.logging_config import bind_request_context, get_logger
from backend.app.services.inference import InferenceService
from backend.app.core.telemetry.registry import get_registry

logger = get_logger(__name__)
router = APIRouter(prefix="/api", tags=["ollama"])


@router.post("/chat")
async def ollama_chat(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Ollama-compatible /api/chat endpoint.

    Supports:
    - Streaming (default) and non-streaming
    - Multi-turn conversations
    - Images via base64
    - Format parameter for JSON mode
    """
    user, api_key = auth

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )

    request_id = f"ollama-chat-{uuid.uuid4().hex[:16]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    # Translate to canonical format
    try:
        canonical = OllamaInTranslator.translate_chat_request(body)
        canonical.request_id = request_id
        canonical.user_id = user.id
        canonical.api_key_id = api_key.id
    except Exception as e:
        logger.warning("ollama_translation_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )

    # Early model validation — reject unknown models before queuing
    registry = get_registry()
    canonical.model, _ = registry.resolve_alias(canonical.model)
    _availability = await model_availability(registry, canonical.model)
    if _availability != AVAILABLE:
        _code, _detail, _headers = openai_error(canonical.model, _availability)
        raise HTTPException(
            status_code=_code, detail=_detail["error"]["message"], headers=_headers
        )

    service = InferenceService(db)

    # Inline DLP prompt gate (no-op unless blocking is on).
    await service.enforce_prompt_dlp(
        canonical, user, api_key, request, endpoint="/api/chat"
    )

    # Ollama defaults to streaming
    if canonical.stream:
        # Check before the 200 goes out: the generator runs too late for a 429.
        await service._check_quota(user, api_key, model=canonical.model)
        return StreamingResponse(
            service.stream_ollama_chat(canonical, user, api_key, request, skip_quota_check=True),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    else:
        response = await service.ollama_chat(canonical, user, api_key, request)
        return response


@router.post("/generate")
async def ollama_generate(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Ollama-compatible /api/generate endpoint.

    For text completion (non-chat) style requests.
    """
    user, api_key = auth

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )

    request_id = f"ollama-gen-{uuid.uuid4().hex[:16]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    try:
        canonical = OllamaInTranslator.translate_generate_request(body)
        canonical.request_id = request_id
        canonical.user_id = user.id
        canonical.api_key_id = api_key.id

        # Convert to chat for unified processing
        chat_canonical = canonical.to_chat_request()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )

    # Early model validation
    registry = get_registry()
    chat_canonical.model, _ = registry.resolve_alias(chat_canonical.model)
    _availability = await model_availability(registry, chat_canonical.model)
    if _availability != AVAILABLE:
        _code, _detail, _headers = openai_error(chat_canonical.model, _availability)
        raise HTTPException(
            status_code=_code, detail=_detail["error"]["message"], headers=_headers
        )

    service = InferenceService(db)

    # Inline DLP prompt gate (no-op unless blocking or redacting is on).
    await service.enforce_prompt_dlp(
        chat_canonical, user, api_key, request, endpoint="/api/generate"
    )

    if canonical.stream:
        # As in /api/chat: check before the 200 goes out.
        await service._check_quota(user, api_key, model=chat_canonical.model)
        return StreamingResponse(
            service.stream_ollama_generate(chat_canonical, user, api_key, request, skip_quota_check=True),
            media_type="application/x-ndjson",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    else:
        response = await service.ollama_generate(chat_canonical, user, api_key, request)
        return response


@router.get("/tags")
async def ollama_tags(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Ollama-compatible /api/tags endpoint.

    Lists available models in Ollama format.
    """
    user, api_key = auth

    registry = get_registry()
    backends = await registry.get_healthy_backends()

    # Collect all models
    models = []
    seen_models = set()

    from backend.app.api.models_api import is_catalog_model

    for backend in backends:
        backend_models = await registry.get_backend_models(backend.id)
        for model in backend_models:
            # Image/video/speech models are not LLMs; listing them here would
            # offer them to an Ollama client as chat models. See
            # models_api.CATALOG_MODALITIES.
            if not is_catalog_model(model):
                continue
            if model.name not in seen_models:
                seen_models.add(model.name)
                models.append({
                    "name": model.name,
                    "model": model.name,
                    "modified_at": model.updated_at.isoformat() if model.updated_at else None,
                    "size": 0,  # We don't track size
                    "digest": "",
                    "details": {
                        "parent_model": model.parent_model or "",
                        "format": model.model_format or "gguf",
                        "family": model.family or "",
                        "parameter_size": model.parameter_count or "",
                        "quantization_level": model.quantization or "",
                    },
                    "context_length": model.context_length,
                    "model_max_context": model.model_max_context,
                })

    # Append model aliases (inherit target model's metadata)
    alias_map = registry.get_alias_cache()
    models_by_name = {m["name"]: m for m in models}
    for alias_name, target_model in sorted(alias_map.items()):
        target = models_by_name.get(target_model)
        if target:
            alias_entry = dict(target)
            alias_entry["name"] = alias_name
            alias_entry["model"] = alias_name
            alias_entry["is_alias"] = True
            alias_entry["alias_target"] = target_model
            models.append(alias_entry)

    return {"models": models}


@router.post("/embeddings")
async def ollama_embeddings(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Ollama-compatible /api/embeddings endpoint.
    """
    return await _embeddings(request, db, auth, "/api/embeddings")


@router.post("/embed")
async def ollama_embed(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    Ollama-compatible /api/embed endpoint: one text or a list.
    """
    return await _embeddings(request, db, auth, "/api/embed")


async def _embeddings(
    request: Request, db: AsyncSession, auth: Tuple[User, ApiKey], endpoint: str
) -> Dict[str, Any]:
    """Answer a request to one of Ollama's two embedding endpoints."""
    user, api_key = auth
    embed = endpoint == "/api/embed"

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid JSON body",
        )

    request_id = f"ollama-emb-{uuid.uuid4().hex[:16]}"
    bind_request_context(request_id=request_id, user_id=user.id)

    try:
        if embed:
            canonical = OllamaInTranslator.translate_embed_request(body)
        else:
            canonical = OllamaInTranslator.translate_embedding_request(body)
        canonical.request_id = request_id
        canonical.user_id = user.id
        canonical.api_key_id = api_key.id
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid request format: {str(e)}",
        )

    # Early model validation
    registry = get_registry()
    canonical.model, _ = registry.resolve_alias(canonical.model)
    _availability = await model_availability(registry, canonical.model)
    if _availability != AVAILABLE:
        _code, _detail, _headers = openai_error(canonical.model, _availability)
        raise HTTPException(
            status_code=_code, detail=_detail["error"]["message"], headers=_headers
        )

    service = InferenceService(db)

    # Inline DLP prompt gate (no-op unless blocking or redacting is on).
    await service.enforce_prompt_dlp(
        canonical, user, api_key, request, endpoint=endpoint
    )

    return await service.ollama_embedding(canonical, user, api_key, request, embed=embed)
