############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# models_api.py: Models listing API endpoints
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Models listing API endpoint."""

import time
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.auth import authenticate_request
from backend.app.api.model_availability import KINDS
from backend.app.core.canonical_schemas import CanonicalModelInfo, CanonicalModelList
from backend.app.core.telemetry.registry import get_registry
from backend.app.db import crud
from backend.app.db.models import MODELLESS_ENGINES, ApiKey, BackendEngine, BackendStatus, Modality, User
from backend.app.db.session import get_async_db

# Modalities published in the general model catalogs (/v1/models, /api/tags,
# /anthropic/v1/models). These are the text-in/text-out families an OpenAI
# client can actually send to a chat, completion, embedding or rerank endpoint.
#
# Image, video and speech models are deliberately excluded: advertising them
# here presents them as LLMs, and a client that picks one for
# /v1/chat/completions gets an error. A client that knows about types asks
# /v1/models?type=all for them; see TYPES.
CATALOG_MODALITIES = frozenset({
    Modality.CHAT,
    Modality.COMPLETION,
    Modality.MULTIMODAL,
    Modality.EMBEDDING,
    Modality.RERANKING,
})


def is_catalog_model(model) -> bool:
    """True when a model belongs in the general LLM catalog.

    Unknown/NULL modality is treated as catalogable so a discovery gap can
    never silently hide a working chat model.
    """
    modality = getattr(model, "modality", None)
    if modality is None:
        return True
    return modality in CATALOG_MODALITIES


# Modalities a user can hold a conversation with. Narrower than
# CATALOG_MODALITIES: embedding and reranking models belong in the API
# catalogs but cannot chat, so pickers that exist to start a conversation
# (the chat UI, the admin core-model config) use this set instead.
CHAT_MODALITIES = frozenset({
    Modality.CHAT,
    Modality.COMPLETION,
    Modality.MULTIMODAL,
})


def is_chat_model(model) -> bool:
    """True when a model can serve a chat conversation.

    Fails open on unknown/NULL modality, same as is_catalog_model: a
    discovery gap must never hide a working chat model from the picker.
    """
    modality = getattr(model, "modality", None)
    if modality is None:
        return True
    return modality in CHAT_MODALITIES


# The `type` of a model in /v1/models, by modality. Also what ?type= accepts,
# next to "text" (the default) and "all".
TYPES = {
    "chat": "chat", "completion": "chat", "multimodal": "chat",
    "embedding": "embedding", "reranking": "reranking",
    "tts": "tts", "stt": "stt",
    "image_generation": "image", "video_generation": "video", "mesh_generation": "mesh",
    "decision": "decision", "extract": "extract",
}
TEXT_TYPES = ("chat", "embedding", "reranking")
_ENDPOINTS = {kind: KINDS[modality][1] for modality, kind in TYPES.items()}

# type -> its on/off setting and the default. What is off is not listed.
_SWITCHES = {
    "tts": ("voice.tts_enabled", False), "stt": ("voice.stt_enabled", False),
    "image": ("img.enabled", True), "video": ("vid.enabled", True), "mesh": ("mesh.enabled", False),
    "decision": ("decisions.enabled", False), "extract": ("extract.enabled", False),
}


def model_type(model) -> str:
    """Unknown/NULL modality is "chat", as in is_catalog_model."""
    modality = getattr(model, "modality", None)
    return TYPES.get(getattr(modality, "value", modality), "chat")


async def _wanted_types(db, asked: Optional[str]) -> set:
    """The types to list for ?type=, without the services that are off."""
    asked = (asked or "text").strip().lower()
    if asked == "text":
        return set(TEXT_TYPES)
    kinds = list(dict.fromkeys(TYPES.values()))
    if asked != "all" and asked not in kinds:
        raise HTTPException(status_code=400, detail={"error": {
            "message": f"'type' must be one of: text, all, {', '.join(kinds)}",
            "type": "invalid_request_error", "param": "type", "code": "invalid_value"}})
    wanted = set()
    for kind in kinds if asked == "all" else [asked]:
        key, default = _SWITCHES.get(kind, (None, True))
        if key is None or await crud.get_config_json(db, key, default):
            wanted.add(kind)
    return wanted


async def _configured(db, registry, wanted: set) -> dict:
    """Models of these types that are named in a setting instead of reported by
    their server: name -> (type, backend names, reads images). Left out when
    every server is down, or is a speech server that reports other models."""
    from backend.app.services.configured_models import get_configured_models

    if not wanted & {"tts", "stt", "decision", "extract"}:
        return {}
    backends = await registry.get_all_backends()
    reported = {b.id: [m.name for m in await registry.get_backend_models(b.id)]
                for b in backends if b.engine in (BackendEngine.TTS, BackendEngine.STT)}
    listed = [name for b in backends if b.status == BackendStatus.HEALTHY for name in reported.get(b.id, ())]
    found = {}
    for name, model in (await get_configured_models(db, backends, listed)).items():
        up = [s for s in model.servers if s.backend is None or (
            s.backend.status == BackendStatus.HEALTHY and not reported.get(s.backend.id))]
        if model.engine in wanted and up:
            found[name] = (model.engine, [s.backend.name for s in up if s.backend is not None], model.images)
    return found


router = APIRouter(tags=["models"])


@router.get("/v1/models")
async def list_models(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
    type: Optional[str] = None,
) -> CanonicalModelList:
    """
    List available models (OpenAI-compatible).

    Returns the text models (chat, embedding, reranking) available across
    healthy backends. ``?type=all`` adds speech, image, video, 3D, decision and
    extraction models, ``?type=tts`` lists one type. Every entry says its
    ``type`` and the ``endpoint`` that uses it.

    They are not in the default list because many chat programs offer all of it
    as chat models, whatever fields an entry has.
    """
    user, api_key = auth

    # TypeSafe's SDK (System One clients pointed at MindRouter) lists models in
    # its own shape and identifies itself with this header; everyone else gets
    # the OpenAI list below. See services/decisions/systemone.py.
    if request.headers.get("x-typesafe-sdk"):
        from backend.app.services.decisions import get_decisions_config
        from backend.app.services.decisions.systemone import typesafe_model_list

        return JSONResponse(typesafe_model_list(await get_decisions_config(db)))

    wanted = await _wanted_types(db, type)
    registry = get_registry()
    backends = await registry.get_healthy_backends()

    # A 3D model may need its license accepted by an administrator first.
    from backend.app.api.mesh_api import license_acceptance
    from backend.app.services.mesh_models import model_gate

    accepted = await license_acceptance(db) if "mesh" in wanted else {}

    # Collect models with their capabilities and backends
    model_data: dict = {}

    for backend in backends:
        # Model-less engines (DLP) serve no inference and never belong in the
        # catalog, even if a stale model row lingered from an engine change.
        if backend.engine in MODELLESS_ENGINES:
            continue
        backend_models = await registry.get_backend_models(backend.id)

        for model in backend_models:
            kind = model_type(model)
            if kind not in wanted or (kind == "mesh" and model_gate(model.name, accepted)):
                continue
            if model.name not in model_data:
                model_data[model.name] = {
                    "type": kind,
                    "backends": [],
                    "capabilities": {
                        "multimodal": False,
                        "embeddings": False,
                        "structured_output": kind in TEXT_TYPES,
                        "thinking": False,
                        "tools": False,
                    },
                    "created": int(model.created_at.timestamp()) if model.created_at else int(time.time()),
                    "context_length": None,
                    "model_max_context": None,
                    "parameter_count": None,
                    "quantization": None,
                    "family": None,
                }

            model_data[model.name]["backends"].append(backend.name)

            # Update capabilities
            if model.supports_multimodal:
                model_data[model.name]["capabilities"]["multimodal"] = True
            if model.supports_thinking:
                model_data[model.name]["capabilities"]["thinking"] = True
            if model.supports_tools:
                model_data[model.name]["capabilities"]["tools"] = True
            if kind == "embedding" or "embed" in model.name.lower():
                model_data[model.name]["capabilities"]["embeddings"] = True

            # Use max context_length across backends
            if model.context_length is not None:
                cur = model_data[model.name]["context_length"]
                if cur is None or model.context_length > cur:
                    model_data[model.name]["context_length"] = model.context_length

            if model.model_max_context is not None:
                cur = model_data[model.name]["model_max_context"]
                if cur is None or model.model_max_context > cur:
                    model_data[model.name]["model_max_context"] = model.model_max_context

            # Take first non-None value for these fields
            if model.parameter_count and not model_data[model.name]["parameter_count"]:
                model_data[model.name]["parameter_count"] = model.parameter_count
            if model.quantization and not model_data[model.name]["quantization"]:
                model_data[model.name]["quantization"] = model.quantization
            if model.family and not model_data[model.name]["family"]:
                model_data[model.name]["family"] = model.family

    # Reasoning controls per model (switch + levels), from the family table
    # in core/reasoning.py, so clients can pick a level the model accepts.
    from backend.app.core.reasoning import profile_for

    text_models = {name: data for name, data in model_data.items() if data["type"] in TEXT_TYPES}
    for name, data in text_models.items():
        data["reasoning"] = profile_for(
            name, family=data["family"], supports_thinking=data["capabilities"]["thinking"]
        ).describe()

    # Sampling the gateway applies per model (admin sampling.policies): the
    # defaults sent when a request omits temperature / top_p, the temperature
    # floor and the max_tokens cap. None = the model server decides. Read
    # per resolved model, so an alias below inherits its target's values,
    # as routing does.
    from backend.app.core.sampling_policy import SamplingPolicy
    from backend.app.services.inference import get_sampling_policy

    for name, data in text_models.items():
        data["sampling"] = ((await get_sampling_policy(name)) or SamplingPolicy()).describe()

    for name, (kind, servers, images) in (await _configured(db, registry, wanted)).items():
        model_data.setdefault(name, {
            "type": kind,
            "backends": servers,
            "capabilities": {
                "multimodal": images, "embeddings": False, "structured_output": False,
                "thinking": False, "tools": False,
            },
            "created": int(time.time()),
        })

    # Append model aliases (inherit target model's metadata)
    alias_map = registry.get_alias_cache()
    for alias_name, target_model in alias_map.items():
        # Decision and extraction servers' models are asked for by their own name.
        if target_model in model_data and model_data[target_model]["type"] not in ("decision", "extract"):
            target = model_data[target_model]
            model_data[alias_name] = {
                **target,
                "is_alias": True,
                "alias_target": target_model,
            }

    # Build response
    models: List[CanonicalModelInfo] = []
    for name, data in sorted(model_data.items()):
        models.append(
            CanonicalModelInfo(
                id=name,
                type=data["type"],
                endpoint=_ENDPOINTS[data["type"]],
                created=data["created"],
                owned_by="mindrouter",
                capabilities=data["capabilities"],
                backends=data["backends"],
                context_length=data.get("context_length"),
                model_max_context=data.get("model_max_context"),
                parameter_count=data.get("parameter_count"),
                quantization=data.get("quantization"),
                family=data.get("family"),
                reasoning=data.get("reasoning"),
                sampling=data.get("sampling"),
                is_alias=data.get("is_alias"),
                alias_target=data.get("alias_target"),
            )
        )

    return CanonicalModelList(data=models)
