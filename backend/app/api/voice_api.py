############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# voice_api.py: Public TTS/STT API endpoints (/v1/audio/*)
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Public voice API endpoints (TTS and STT) with API key authentication.

Choosing a server, waiting for it and recording the request is in
services/speech.py, which the chat page uses too.
"""

import re
from typing import List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.auth import authenticate_request
from backend.app.api.model_availability import model_availability, openai_error
from backend.app.core.client_ip import get_client_ip
from backend.app.core.quota_budget import effective_token_budget, token_quota_exceeded
from backend.app.core.rpm_limits import enforce_rpm, real_model_name
from backend.app.core.telemetry.registry import get_registry
from backend.app.db import crud
from backend.app.db.models import ApiKey, Modality, User
from backend.app.db.session import get_async_db
from backend.app.logging_config import get_logger
from backend.app.services import key_usage, speech

logger = get_logger(__name__)
router = APIRouter(prefix="/v1/audio", tags=["voice"])


# Permitted characters in a voice/STT model name. Broad enough for any real
# TTS/STT model name while rejecting the HTML/script metacharacters that would
# otherwise let a hostile model name become stored XSS in admin request views.
# This is a FORMAT check only; services/speech.py checks that a server has it.
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/\-]{1,128}$")
_AUDIO_FORMAT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,16}\Z")


def _validate_model_format(model: str) -> None:
    """Raise HTTP 400 if ``model`` contains disallowed characters."""
    if not isinstance(model, str) or not _MODEL_NAME_RE.match(model):
        raise HTTPException(status_code=400, detail="Invalid model name")


class TTSRequest(BaseModel):
    """OpenAI-compatible TTS request body."""

    model: str = "kokoro"
    input: str
    voice: str = "af_heart"
    response_format: str = "mp3"
    speed: float = Field(default=1.0, ge=0.25, le=4.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _check_quota(
    db: AsyncSession, user: User, api_key: ApiKey = None, model: Optional[str] = None
):
    """Check that the user has quota left and is under their aggregate
    requests-per-minute limit and, when the request has one, ``model``'s own.
    A request that passes counts as one use of the key."""
    await crud.reset_quota_if_needed(db, user.id)
    quota = await crud.get_user_quota(db, user.id)
    budget = effective_token_budget(user, quota)
    if quota and budget > 0 and quota.tokens_used >= budget:
        raise token_quota_exceeded(quota, budget)

    await enforce_rpm(user, quota, api_key, model)
    key_usage.record(getattr(api_key, "id", None))


async def _record_and_complete(
    db: AsyncSession,
    user: User,
    api_key: ApiKey,
    http_request: Request,
    endpoint: str,
    modality: Modality,
    token_cost: int,
    model: str,
    error_message: Optional[str] = None,
):
    """Record a finished request, charge it, and commit. For /v1/moderations,
    whose answers do not come from one scheduled server; speech requests are
    recorded by services/speech.py."""
    db_request = await crud.create_request(
        db=db,
        user_id=user.id,
        api_key_id=api_key.id,
        endpoint=endpoint,
        model=model,
        modality=modality,
        client_ip=get_client_ip(http_request),
        user_agent=http_request.headers.get("user-agent"),
    )

    if error_message:
        await crud.update_request_failed(db, db_request.id, error_message)
    else:
        await crud.update_request_completed(
            db, db_request.id,
            prompt_tokens=token_cost,
            completion_tokens=0,
            tokens_estimated=True,
        )
        await crud.update_quota_usage(db, user.id, token_cost)

    await db.commit()

    if not error_message:
        await crud.incr_quota_redis(user.id, token_cost)


# ---------------------------------------------------------------------------
# POST /v1/audio/speech   (TTS)
# ---------------------------------------------------------------------------

@router.post("/speech")
async def tts_speech(
    request: Request,
    body: TTSRequest,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    OpenAI-compatible text-to-speech endpoint.

    Goes through the scheduler to a TTS server (Kokoro).
    Requires API key authentication.
    """
    user, api_key = auth

    model = real_model_name(body.model)
    await _check_quota(db, user, api_key, model=model)

    _validate_model_format(body.model)
    # It becomes part of the answer's Content-Type.
    if body.response_format and not _AUDIO_FORMAT_RE.match(body.response_format):
        raise HTTPException(status_code=400, detail="Invalid response_format")

    if not body.input.strip():
        raise HTTPException(status_code=400, detail="No text provided")

    # Read TTS config from DB (same as chat.py)
    tts_enabled = await crud.get_config_json(db, "voice.tts_enabled", False)
    if not tts_enabled:
        raise HTTPException(status_code=404, detail="TTS is not enabled")

    try:
        return await speech.speak(
            db, user=user, api_key=api_key, http_request=request, endpoint="/v1/audio/speech",
            payload={
                "model": model,
                "input": body.input,
                "voice": body.voice,
                "speed": body.speed,
                "response_format": body.response_format,
            },
        )
    except speech.UnknownModel:
        code, detail, headers = openai_error(
            model, await model_availability(get_registry(), model, Modality.TTS))
        raise HTTPException(status_code=code, detail=detail, headers=headers) from None


# ---------------------------------------------------------------------------
# POST /v1/audio/transcriptions   (STT)
# ---------------------------------------------------------------------------

_STT_RESPONSE_FORMATS = {"json", "text", "verbose_json", "srt", "vtt"}
_STT_TEXT_FORMATS = {"text", "srt", "vtt"}

# OpenAI's name for the field, brackets included. Speaches reads it under
# exactly this name and ignores "timestamp_granularities" without them.
_STT_GRANULARITIES_FIELD = "timestamp_granularities[]"
_STT_GRANULARITIES = ("word", "segment")


def _parse_granularities(values: Optional[List[str]], fmt: str) -> List[str]:
    """Validate ``timestamp_granularities[]``; raise HTTP 400 when it is unusable.

    Returns the distinct values in the order given, or [] when the caller sent
    none. Duplicates are dropped because Speaches asserts the list is one of a
    few exact combinations and answers ["word", "word"] with a 500.
    """
    if not isinstance(values, list):   # omitted (None, or the Form default in a direct call)
        return []
    granularities: List[str] = []
    for value in values:
        name = value.strip().lower()
        if not name:
            continue   # an empty form field means "not given", as for the other fields
        if name not in _STT_GRANULARITIES:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid {_STT_GRANULARITIES_FIELD} value '{value[:40]}'. "
                       f"Supported: {', '.join(_STT_GRANULARITIES)}",
            )
        if name not in granularities:
            granularities.append(name)
    if granularities and fmt != "verbose_json":
        raise HTTPException(
            status_code=400,
            detail=f"{_STT_GRANULARITIES_FIELD} requires response_format=verbose_json "
                   f"(got '{fmt}')",
        )
    return granularities


# OpenAI-dialect STT model names. Clients following OpenAI conventions send
# these; the backing Whisper server only knows its locally-installed model
# name, so forwarding them verbatim 404s upstream (surfaced as an opaque 502
# before 2.8.43). Treat them as aliases for the operator-configured model.
# Other explicit names still pass through, so a second installed model stays
# reachable by its real name.
_STT_MODEL_ALIASES = {
    "whisper", "whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe",
    "default", "default-stt",
}


@router.post("/transcriptions")
async def stt_transcriptions(
    request: Request,
    file: UploadFile = File(...),
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    response_format: Optional[str] = Form(None),
    timestamp_granularities: Optional[List[str]] = Form(
        None,
        alias=_STT_GRANULARITIES_FIELD,
        description=(
            "Timestamps to return, 'word' and/or 'segment' (repeat the field for both). "
            "Requires response_format=verbose_json. 'word' fills `words`; segments are "
            "always returned."
        ),
    ),
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """
    OpenAI-compatible speech-to-text endpoint.

    Goes through the scheduler to an STT server (Whisper).
    Requires API key authentication.
    """
    user, api_key = auth

    stt_default = real_model_name(await crud.get_config_json(db, "voice.stt_model", None) or "whisper-large-v3-turbo")
    requested_model = (model or "").strip()
    if not requested_model or requested_model.lower() in _STT_MODEL_ALIASES:
        stt_model = stt_default
    else:
        stt_model = real_model_name(requested_model)

    await _check_quota(db, user, api_key, model=stt_model)

    if model is not None and model.strip():
        _validate_model_format(model.strip())

    fmt = response_format.lower() if isinstance(response_format, str) else "json"
    if fmt not in _STT_RESPONSE_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid response_format '{response_format}'. "
                   f"Supported: {', '.join(sorted(_STT_RESPONSE_FORMATS))}",
        )
    granularities = _parse_granularities(timestamp_granularities, fmt)

    # Read STT config from DB (same as chat.py)
    stt_enabled = await crud.get_config_json(db, "voice.stt_enabled", False)
    if not stt_enabled:
        raise HTTPException(status_code=404, detail="STT is not enabled")

    audio_data = await file.read()

    # An empty upload is a client bug — most often a recorder stopped before it
    # flushed its first chunk. Upstream answers it with a 500 ("Failed to decode
    # audio"), which this endpoint used to pass through as "STT service error",
    # pointing the operator at a healthy speech service instead of at the
    # recording. Reject it here, in the caller's terms.
    #
    # Only a genuinely EMPTY body is rejected on size. A short-but-real clip can
    # be surprisingly small, so anything with bytes in it still goes upstream —
    # a frameless-but-non-empty container is caught by the decode check on the
    # response instead. Validation-style failure, so it is not recorded as a
    # request, matching the response_format check above.
    if not audio_data:
        raise HTTPException(
            status_code=400,
            detail=(
                "No audio detected — the uploaded file is empty. If you were "
                "recording, the capture may have stopped before any audio was "
                "written."
            ),
        )

    data = {"model": stt_model, "response_format": fmt}
    if language:
        data["language"] = language
    if granularities:
        # A list value is sent as a repeated multipart field.
        data[_STT_GRANULARITIES_FIELD] = granularities

    try:
        resp = await speech.transcribe(
            db, user=user, api_key=api_key, http_request=request, endpoint="/v1/audio/transcriptions",
            file=(file.filename or "audio.webm", audio_data, file.content_type or "application/octet-stream"),
            data=data, default=stt_default, timeout=600.0,
        )
    except speech.UnknownModel:
        raise speech.unknown_stt_model(stt_model, stt_default) from None

    if fmt in _STT_TEXT_FORMATS:
        content_types = {"text": "text/plain", "srt": "text/plain", "vtt": "text/vtt"}
        return StreamingResponse(
            iter([resp.content]),
            media_type=content_types.get(fmt, "text/plain"),
        )

    return JSONResponse(resp.json())
