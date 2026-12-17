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
from typing import List, Tuple

from backend.app.core import claude_code_ids

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.auth import authenticate_request
from backend.app.core.canonical_schemas import CanonicalModelInfo, CanonicalModelList
from backend.app.core.telemetry.registry import get_registry
from backend.app.db.models import MODELLESS_ENGINES, ApiKey, BackendEngine, Modality, User
from backend.app.db.session import get_async_db

# Modalities published in the general model catalogs (/v1/models, /api/tags,
# /anthropic/v1/models). These are the text-in/text-out families an OpenAI
# client can actually send to a chat, completion, embedding or rerank endpoint.
#
# Image, video and speech models are deliberately excluded: advertising them
# here presents them as LLMs, and a client that picks one for
# /v1/chat/completions gets a confusing failure. Each has its own discovery
# endpoint — /v1/images/models, /videos/models, /v1/audio/voices.
CATALOG_MODALITIES = frozenset({
    Modality.CHAT,
    Modality.COMPLETION,
    Modality.MULTIMODAL,
    Modality.EMBEDDING,
    Modality.RERANKING,
})


def _effective_modality(model):
    """The modality routing/display should use: an admin override (migration
    100) wins over the discovery heuristic; NULL falls back to `modality`."""
    override = getattr(model, "modality_override", None)
    if override is not None:
        return override
    return getattr(model, "modality", None)


def is_catalog_model(model) -> bool:
    """True when a model belongs in the general LLM catalog.

    Unknown/NULL modality is treated as catalogable so a discovery gap can
    never silently hide a working chat model.
    """
    modality = _effective_modality(model)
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
    modality = _effective_modality(model)
    if modality is None:
        return True
    return modality in CHAT_MODALITIES

router = APIRouter(tags=["models"])


@router.get("/v1/models")
async def list_models(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
) -> CanonicalModelList:
    """
    List available models (OpenAI-compatible).

    Returns all models available across healthy backends.
    """
    user, api_key = auth

    # TypeSafe's SDK (System One clients pointed at MindRouter) lists models in
    # its own shape and identifies itself with this header; everyone else gets
    # the OpenAI list below. See services/decisions/systemone.py.
    if request.headers.get("x-typesafe-sdk"):
        from backend.app.services.decisions import get_decisions_config
        from backend.app.services.decisions.systemone import typesafe_model_list

        return JSONResponse(typesafe_model_list(await get_decisions_config(db)))

    # Anthropic clients (Claude Code, the Anthropic SDK) pointed at the bare
    # host call /v1/models and expect the Anthropic Models API shape
    # ({data: [{id, type: "model", created_at, ...}]}), not the OpenAI one.
    # Two signals identify them, and either is enough:
    #   * the anthropic-version header — which the Anthropic SDK sends on every
    #     call, but NOT on Claude Code's gateway model-discovery fetch;
    #   * a Claude Code User-Agent (claude-cli/… or claude-code/…) — which the
    #     discovery fetch DOES send (it carries only the credential headers).
    # Keying on anthropic-version alone made discovery return the OpenAI shape,
    # so Claude Code saw no models. Serve the same projection
    # /anthropic/v1/models serves, so a bare-host base URL works too.
    #
    # Claude Code's own requests (its User-Agent) additionally get the picker
    # view: every non-Claude id is rewritten to claude-router-<hex> so the
    # /model picker keeps it. See core/claude_code_ids.py.
    # Claude Desktop's picker filters the same way and gets the same view.
    claude_code_view = claude_code_ids.wants_picker_view(request.headers.get("user-agent", ""))
    if request.headers.get("anthropic-version") or claude_code_view:
        return JSONResponse(await anthropic_catalog(request, db))

    models = await _collect_catalog_models()
    return CanonicalModelList(data=models)


async def anthropic_catalog(request: Request, db: AsyncSession) -> dict:
    """The catalog in Anthropic's list shape for this client. Serves both
    /v1/models (Anthropic clients) and /anthropic/v1/models, so the two paths
    return the same body for the same client."""
    from backend.app.services.decisions import get_decisions_config

    models = await _collect_catalog_models()
    try:
        cfg = await get_decisions_config(db)
        auto_enabled = bool(cfg.get("enabled")) and bool(cfg.get("auto_model"))
    except Exception:
        # The decisions config only adds the auto entry: if it cannot be read,
        # list the catalog without it rather than fail the endpoint.
        auto_enabled = False
    claude_code_view = claude_code_ids.wants_picker_view(request.headers.get("user-agent", ""))
    return anthropic_model_list(models, auto_enabled=auto_enabled, claude_code_view=claude_code_view)


async def _collect_catalog_models() -> List[CanonicalModelInfo]:
    """The catalog every listing is projected from: healthy backends, the
    modality filter, per-model capabilities and reasoning profile, and the
    alias map. One source of truth for /v1/models, /anthropic/v1/models and
    /api/tags, so they cannot disagree about which models exist."""
    registry = get_registry()
    backends = await registry.get_healthy_backends()

    # Collect models with their capabilities and backends
    model_data: dict = {}

    for backend in backends:
        # Model-less engines (DLP) serve no inference and never belong in the
        # catalog, even if a stale model row lingered from an engine change.
        if backend.engine in MODELLESS_ENGINES:
            continue
        backend_models = await registry.get_backend_models(backend.id)

        for model in backend_models:
            if not is_catalog_model(model):
                continue
            if model.name not in model_data:
                model_data[model.name] = {
                    "backends": [],
                    "capabilities": {
                        "multimodal": False,
                        "embeddings": False,
                        "structured_output": True,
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
            if "embed" in model.name.lower():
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

    for name, data in model_data.items():
        data["reasoning"] = profile_for(
            name, family=data["family"], supports_thinking=data["capabilities"]["thinking"]
        ).describe()

    # Append model aliases (inherit target model's metadata)
    alias_map = registry.get_alias_cache()
    for alias_name, target_model in alias_map.items():
        if target_model in model_data:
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
                created=data["created"],
                owned_by="mindrouter",
                capabilities=data["capabilities"],
                backends=data["backends"],
                context_length=data["context_length"],
                model_max_context=data["model_max_context"],
                parameter_count=data["parameter_count"],
                quantization=data["quantization"],
                family=data["family"],
                reasoning=data.get("reasoning"),
                is_alias=data.get("is_alias"),
                alias_target=data.get("alias_target"),
            )
        )

    return models


def anthropic_model_list(
    models: List[CanonicalModelInfo], *, auto_enabled: bool = False, claude_code_view: bool = False,
) -> dict:
    """The same catalog in Anthropic's Models API shape, for
    /anthropic/v1/models.

    A projection of the OpenAI-shaped list above — the same registry
    snapshot, never a second source of truth — so the two listings cannot
    disagree about which models exist. The shape follows Anthropic's
    published Models API (https://platform.claude.com/docs/en/api/models/list):
    each entry has ``id`` (not ``name``), ``type: "model"``, an RFC 3339
    ``created_at``, nested ``capabilities`` ({supported: bool} per key),
    ``lifecycle``, ``line``, ``max_input_tokens`` and ``max_tokens``. A
    strict Anthropic client (the SDK, Claude Code) parses this shape; the
    earlier ``name``/flat-booleans shape was not it and showed no models.

    ``auto`` is listed first, and only when auto mode is actually available
    on this server (decisions.enabled and a decision model configured): a
    client that never sees the id cannot send it.

    ``claude_code_view`` rewrites each entry's id for Claude Code's ``/model``
    picker, which only keeps ids containing ``claude``/``anthropic``: a model
    whose id does not name Claude is listed under ``claude-router-<hex>`` (with
    a ``[1m]`` mark for a one-million-token window) and carries ``source_model``
    so the real name is recoverable. See core/claude_code_ids.py.
    """
    entries: List[dict] = []
    if auto_enabled:
        entries.append(_anthropic_auto_entry(claude_code_view=claude_code_view))
    for model in models:
        entries.append(_anthropic_model_entry(model, claude_code_view=claude_code_view))
    return {
        "data": entries,
        "has_more": False,
        "first_id": entries[0]["id"] if entries else None,
        "last_id": entries[-1]["id"] if entries else None,
    }


def _anthropic_auto_entry(*, claude_code_view: bool = False) -> dict:
    """The ``auto`` pseudo-model: a decision model picks the real one per
    request. Listed only when auto mode is enabled. In the Claude Code view its
    id is rewritten like any other non-Claude id, so the picker keeps it."""
    listed_id = claude_code_ids.encode("auto") if claude_code_view else "auto"
    entry = {
        "id": listed_id,
        "type": "model",
        "display_name": "Auto (decided per request)",
        "created_at": _rfc3339(0),
        "lifecycle": "active",
        "line": None,
        "max_input_tokens": None,
        "max_tokens": None,
        "capabilities": _anthropic_capabilities(
            multimodal=False, thinking=False, structured_output=True, tools=False,
            extra={"decisions": {"supported": True}},
        ),
    }
    if claude_code_view and listed_id != "auto":
        entry["source_model"] = "auto"
    return entry


def _anthropic_model_entry(model: CanonicalModelInfo, *, claude_code_view: bool = False) -> dict:
    caps = model.capabilities or {}
    listed_id = claude_code_ids.encode(model.id, one_million=bool(model.context_length and model.context_length >= 1_000_000)) if claude_code_view else model.id
    entry: dict = {
        "id": listed_id,
        "type": "model",
        "display_name": _display_name(model),
        "created_at": _rfc3339(model.created),
        "lifecycle": "active",
        "line": _line_for(model),
        "max_input_tokens": model.context_length,
        "max_tokens": model.model_max_context,
        "capabilities": _anthropic_capabilities(
            multimodal=bool(caps.get("multimodal")),
            thinking=bool(caps.get("thinking")),
            structured_output=bool(caps.get("structured_output", True)),
            tools=bool(caps.get("tools")),
        ),
    }
    # In the Claude Code view, a rewritten id carries the real name so a client
    # (or an operator reading the list) can see what the hex stands for.
    if claude_code_view and listed_id != model.id:
        entry["source_model"] = model.id
    # MindRouter additions a strict Anthropic parser ignores (the same bet
    # typesafe_model_list makes): the reasoning profile and alias info.
    if model.reasoning:
        entry["reasoning"] = model.reasoning
    if model.is_alias:
        entry["is_alias"] = True
        entry["alias_target"] = model.alias_target
    return entry


def _anthropic_capabilities(
    *, multimodal: bool, thinking: bool, structured_output: bool, tools: bool,
    extra: dict | None = None,
) -> dict:
    """Anthropic's nested capability shape: every known key present, each a
    {supported: bool} object. The keys Anthropic publishes; MindRouter's flat
    booleans map onto them. Unknown-to-Anthropic keys (decisions) ride in
    ``extra`` and are ignored by a strict parser."""
    out: dict = {
        "image_input": {"supported": multimodal},
        "pdf_input": {"supported": False},
        "structured_outputs": {"supported": structured_output},
        "thinking": {
            "supported": thinking,
            "types": {
                "enabled": {"supported": thinking},
                "adaptive": {"supported": thinking},
                "disabled": {"supported": True},
                "between_tools": {"supported": False},
            },
        },
        "effort": {
            "supported": thinking,
            "low": {"supported": thinking},
            "medium": {"supported": thinking},
            "high": {"supported": thinking},
            "xhigh": {"supported": thinking},
            "max": {"supported": thinking},
        },
        "batch": {"supported": False},
        "citations": {"supported": False},
        "code_execution": {"supported": False},
        "server_tools": {"supported": False, "code_execution": {"supported": False}, "web_search": {"supported": False}},
        "context_management": {"supported": False},
        "async_tools": {"supported": False},
    }
    if tools:
        out["server_tools"] = {"supported": True, "code_execution": {"supported": False}, "web_search": {"supported": False}}
    if extra:
        out.update(extra)
    return out


def _rfc3339(epoch: int) -> str:
    """Anthropic's created_at is an RFC 3339 datetime string (or an epoch when
    the release date is unknown). Convert the catalog's epoch seconds."""
    from datetime import datetime, timezone

    if not epoch:
        return "1970-01-01T00:00:00Z"
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _line_for(model: CanonicalModelInfo) -> str | None:
    """Anthropic's ``line`` (opus/sonnet/haiku/…). MindRouter has no Claude
    lines; map the family when it names one, else null (do not infer from id)."""
    family = (model.family or "").lower()
    for line in ("opus", "sonnet", "haiku", "fable", "mythos"):
        if line in family:
            return line
    return None


def _display_name(model: CanonicalModelInfo) -> str:
    """A human-readable name: the family when known, else the raw id."""
    if model.family:
        return f"{model.family} ({model.id})"
    return model.id
