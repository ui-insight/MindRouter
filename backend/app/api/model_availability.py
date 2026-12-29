############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# model_availability.py: 404-vs-503 decision for model routing
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Tell "no such model" apart from "every replica is down right now".

``registry.model_exists()`` means *routable* — it only counts HEALTHY
backends. So when all replicas of a configured model go down at once, every
API surface reported 404 ``model_not_found``, which reads as "this model does
not exist here" and sends callers hunting for a configuration or catalog
problem instead of a capacity one.

That is not hypothetical: on 2026-09-09 all five ``qwen/qwen3.8-27b``
replicas exited within one second of each other, and clients saw 404 for the
~2 minutes it took them to restart.

A configured model with no healthy backend is now **503** with
``Retry-After``, which is both truthful and actionable. A genuinely unknown
model is still 404. The decision lives here so every surface agrees.

A model of another kind (a chat request naming a speech model) is 404 too, with
a message that says what it is and where to use it. Before 2.9.139 such a
request was sent to the speech, image or video server.
"""

from typing import Any, Dict, Optional, Tuple

AVAILABLE = "available"
UNAVAILABLE = "unavailable"  # configured, but no healthy backend right now
UNKNOWN = "unknown"  # no such model anywhere in the fleet

# Advisory retry delay. Backend health checks run on a short cycle, so a
# transient all-replicas-down window typically clears in well under a minute.
RETRY_AFTER_SECONDS = 30


# By modality: what such a model is called, and the endpoint that uses it.
KINDS = {
    "chat": ("a chat model", "/v1/chat/completions"),
    "completion": ("a chat model", "/v1/chat/completions"),
    "multimodal": ("a chat model", "/v1/chat/completions"),
    "embedding": ("an embedding model", "/v1/embeddings"),
    "reranking": ("a reranking model", "/v1/rerank"),
    "tts": ("a text-to-speech model", "/v1/audio/speech"),
    "stt": ("a speech-to-text model", "/v1/audio/transcriptions"),
    "image_generation": ("an image model", "/v1/images/generations"),
    "video_generation": ("a video model", "/v1/videos"),
    "mesh_generation": ("a 3D model generator", "/v1/meshes"),
    "decision": ("a decision model", "/v1/systemone"),
    "extract": ("an extraction model", "/v1/systemone/extract"),
}


async def model_availability(registry: Any, model_name: str, modality: Any = None) -> str:
    """Classify a model as AVAILABLE, UNAVAILABLE, or UNKNOWN for a request of
    this modality (None: any text request). For a model of another kind the
    answer is that kind, a key of KINDS: the functions below treat it as
    UNKNOWN with a better message."""
    wanted = () if modality is None else (modality,)
    if await registry.model_exists(model_name, *wanted):
        return AVAILABLE
    if await registry.model_is_configured(model_name, *wanted):
        return UNAVAILABLE
    try:
        found = await registry.model_kind(model_name)
    except Exception:
        return UNKNOWN  # only the wording depends on it
    kind = getattr(found, "value", None)
    return kind if kind in KINDS and found != modality else UNKNOWN


def unavailable_message(model_name: str, availability: str) -> str:
    if availability in KINDS:
        what, endpoint = KINDS[availability]
        return f"The model '{model_name}' is {what} and cannot be used here. Use it through {endpoint}."
    if availability == UNAVAILABLE:
        return (
            f"The model '{model_name}' is temporarily unavailable — no healthy "
            f"backend is currently serving it. Please retry shortly."
        )
    return f"The model '{model_name}' does not exist"


def openai_error(model_name: str, availability: str) -> Tuple[int, Dict[str, Any], Optional[Dict[str, str]]]:
    """(status_code, detail, headers) in the OpenAI error envelope."""
    if availability == UNAVAILABLE:
        return (
            503,
            {
                "error": {
                    "message": unavailable_message(model_name, availability),
                    "type": "service_unavailable",
                    "code": "model_unavailable",
                }
            },
            {"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    return (
        404,
        {
            "error": {
                "message": unavailable_message(model_name, availability),
                "type": "invalid_request_error",
                "code": "model_not_found",
            }
        },
        None,
    )
