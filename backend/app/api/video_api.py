############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# video_api.py: OpenAI-compatible video generation endpoints (/v1/videos).
#
# v1 scope: text-to-video, single clip. The endpoint persists a job and
# returns 202 immediately; a gateway-side runner (video_runner, built next)
# claims queued jobs and drives the async worker. Nothing here enters
# InferenceService._proxy_with_retry — video is fully async by design
# (see docs/video-generation-plan.md).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Public video generation API (/v1/videos)."""

import secrets
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import os

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.api.model_availability import (
    AVAILABLE,
    UNKNOWN,
    model_availability,
    openai_error,
)
from backend.app.api.auth import authenticate_request
from backend.app.core.quota_budget import effective_token_budget, token_quota_exceeded
from backend.app.core.rpm_limits import enforce_rpm
from backend.app.core.telemetry.registry import get_registry
from backend.app.db import crud
from backend.app.db.models import (
    ApiKey,
    BackendEngine,
    Modality,
    User,
    VideoJob,
    VideoJobStatus,
)
from backend.app.db.session import get_async_db
from backend.app.logging_config import bind_request_context, get_logger
from backend.app.settings import get_settings

router = APIRouter(prefix="/v1", tags=["video"])
logger = get_logger(__name__)

# Map the gateway's fine-grained job status onto the OpenAI-shaped external
# status (stock SDK polling loops expect in_progress, not planning/rendering).
_EXTERNAL_STATUS = {
    VideoJobStatus.QUEUED: "queued",
    VideoJobStatus.PLANNING: "in_progress",
    VideoJobStatus.RENDERING: "in_progress",
    VideoJobStatus.ASSEMBLING: "in_progress",
    VideoJobStatus.COMPLETED: "completed",
    VideoJobStatus.FAILED: "failed",
    VideoJobStatus.CANCELLED: "cancelled",
}


def _unix(dt) -> Optional[int]:
    return int(dt.timestamp()) if dt else None


def _job_to_dict(job: VideoJob, project=None, shot=None) -> Dict[str, Any]:
    """Render a job as the OpenAI-shaped video object echoed by every endpoint.

    ``project`` adds model/size/fps/quality; ``shot`` adds the honored request
    parameters (seed, requested seconds, start/end image asset ids) so clients
    can tell exactly what the render used — previously these were accepted but
    never echoed, making honored params indistinguishable from dropped ones.
    Both are included on create and single-job GET; the list endpoint stays
    lean (job rows only).
    """
    obj: Dict[str, Any] = {
        "id": job.job_uuid,
        "object": "video",
        "status": _EXTERNAL_STATUS.get(job.status, "queued"),
        "progress": round(job.progress or 0.0, 1),
        "created_at": _unix(job.created_at),
        "started_at": _unix(job.started_at),
        "completed_at": _unix(job.completed_at),
        "expires_at": _unix(job.expires_at),
        "content_url": (
            f"/v1/videos/{job.job_uuid}/content" if job.output_asset_id else None
        ),
        "error": (
            {"code": job.error_code, "message": job.error_message}
            if job.error_code
            else None
        ),
        "usage": {
            "duration_seconds": job.duration_seconds,
            "gpu_seconds": job.gpu_seconds,
            "token_equivalent": job.token_equivalent,
        },
    }
    if project is not None:
        obj.update(
            {
                "model": project.model,
                "size": project.size,
                "fps": project.fps,
                "quality": (
                    project.quality.value
                    if hasattr(project.quality, "value")
                    else project.quality
                ),
            }
        )
    if shot is not None:
        obj.update(
            {
                "seed": shot.seed,
                "seconds": shot.seconds,
                # Asset ids echo exactly as the client sent them (public id ==
                # the id POST /v1/videos/assets returned); null when unused.
                "start_image_asset_id": shot.first_frame_asset_id,
                "end_image_asset_id": shot.last_frame_asset_id,
            }
        )
    return obj


async def _client_ip(request: Request) -> Optional[str]:
    return (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or request.headers.get("x-real-ip")
        or (request.client.host if request.client else None)
    )


# NOTE: /videos/models MUST be declared before /videos/{video_id} or the path
# param would swallow "models".
@router.get("/videos/models")
async def list_video_models(
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Capability discovery. The UI renders its controls from this so the
    preset matrix has exactly one source of truth."""
    allowed_sizes = await crud.get_config_json(
        db, "vid.allowed_sizes", "1280x704,704x1280,1024x576,768x448"
    )
    min_seconds = int(await crud.get_config_json(db, "vid.min_seconds", 4))
    max_seconds = int(await crud.get_config_json(db, "vid.max_total_seconds", 30))
    registry = get_registry()
    models = []
    for name in await _video_model_names(registry):
        models.append(
            {
                "id": name,
                "supported_sizes": [s.strip() for s in allowed_sizes.split(",") if s.strip()],
                # Duration is a continuous whole-second range, not a preset list.
                "min_seconds": min_seconds,
                "max_seconds": max_seconds,
                "supported_fps": [24],
                "supported_qualities": ["draft", "standard", "final"],
                "supports_text_to_video": True,
                # Image conditioning ships: start_image_asset_id (i2v) and
                # end_image_asset_id (keyframe) are honored end-to-end by the
                # worker (release 2.8.30). These were stale False literals from
                # the t2v-only phase — fixed in 2.8.42.
                "supports_image_to_video": True,
                "supports_keyframes": True,
                "max_shots": 1,
                "license_notice": "AI-generated",
            }
        )
    return {"object": "list", "data": models}


async def _video_model_names(registry) -> list:
    """Names of models served by any video-engine backend (deduped)."""
    names: list = []
    seen = set()
    for backend in await registry.get_all_backends():
        if getattr(backend, "engine", None) != BackendEngine.VIDEO:
            continue
        for model in await registry.get_backend_models(backend.id):
            name = getattr(model, "name", None)
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


async def submit_video_job(
    db: AsyncSession,
    user: User,
    api_key: ApiKey,
    body: Dict[str, Any],
    *,
    endpoint: str = "/v1/videos",
    client_ip: Optional[str] = None,
    user_agent: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate a video request and enqueue a job. THE single create path —
    both the public API (create_video) and the dashboard route call this, so
    identical bodies produce identical results (no images-style split-brain).
    Raises HTTPException on any gate. Returns the job object."""
    # ── Access control ───────────────────────────────────────────
    if not await crud.get_config_json(db, "vid.enabled", True):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Video generation is currently disabled",
        )
    if not user.video_generation_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Video generation is not enabled for your account. Contact an administrator.",
        )

    # Surface any field MindRouter would silently drop (typos, wrong-API fields,
    # unsupported-in-v1 params). Runs at the global field_validation setting
    # ('log' by default — dark launch; flips to reject fleet-wide later).
    from backend.app.core.translators.field_validation import (
        VIDEO_ACCEPTED,
        VIDEO_DIALECT_HINTS,
        VIDEO_IGNORED,
        validate_request_fields,
    )

    validate_request_fields(
        body, dialect="video",
        accepted=VIDEO_ACCEPTED, ignored=VIDEO_IGNORED, hints=VIDEO_DIALECT_HINTS,
    )

    job_uuid = f"vid-{uuid.uuid4().hex[:24]}"
    bind_request_context(request_id=job_uuid, user_id=user.id)

    prompt = body.get("prompt")
    if not prompt or not str(prompt).strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="'prompt' is required")

    # ── Config defaults + guardrails ─────────────────────────────
    default_model = await crud.get_config_json(db, "vid.default_model", "lightricks/ltx-2.3-distilled")
    default_size = await crud.get_config_json(db, "vid.default_size", "1280x704")
    default_seconds = str(await crud.get_config_json(db, "vid.default_seconds", 5))
    default_fps = await crud.get_config_json(db, "vid.default_fps", 24)
    default_quality = await crud.get_config_json(db, "vid.default_quality", "standard")
    allowed_sizes_str = await crud.get_config_json(
        db, "vid.allowed_sizes", "1280x704,704x1280,1024x576,768x448"
    )
    allowed_sizes = [s.strip() for s in allowed_sizes_str.split(",") if s.strip()]
    min_seconds = int(await crud.get_config_json(db, "vid.min_seconds", 4))
    max_seconds = int(await crud.get_config_json(db, "vid.max_total_seconds", 30))
    max_per_user = await crud.get_config_json(db, "vid.max_concurrent_jobs_per_user", 1)

    model = body.get("model") or default_model
    size = str(body.get("size") or default_size)
    seconds = str(body.get("seconds") or default_seconds)
    fps = int(body.get("fps") or default_fps)
    quality = body.get("quality") or default_quality

    # Sizes are a fixed preset menu (torch.compile shape set). Duration is a
    # continuous whole-second slider: frames = 24*seconds + 1 (always 8k+1).
    if allowed_sizes and size not in allowed_sizes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Size '{size}' is not allowed. Allowed: {', '.join(allowed_sizes)}",
        )
    try:
        sec_val = float(seconds)
        sec_int = int(sec_val)
    except (ValueError, TypeError):
        sec_val, sec_int = -1.0, -1
    if sec_val != sec_int or not (min_seconds <= sec_int <= max_seconds):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Duration must be a whole number of seconds between {min_seconds} and {max_seconds}.",
        )
    seconds = str(sec_int)
    if quality not in ("draft", "standard", "final"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Quality '{quality}' is not valid (draft|standard|final)",
        )

    # ── Model validation ─────────────────────────────────────────
    registry = get_registry()
    model, _ = registry.resolve_alias(model)
    _availability = await model_availability(registry, model, Modality.VIDEO_GENERATION)
    if _availability != AVAILABLE:
        _code, _detail, _headers = openai_error(model, _availability)
        raise HTTPException(status_code=_code, detail=_detail, headers=_headers)
    # The check above compares names in the database, where "ltx " and "ltx" are
    # equal. Go on with the served name, so its limit and its record apply.
    served = {n.casefold(): n for n in await _video_model_names(registry)}
    if model.strip().casefold() not in served:
        _code, _detail, _headers = openai_error(model, UNKNOWN)
        raise HTTPException(status_code=_code, detail=_detail, headers=_headers)
    model = served[model.strip().casefold()]

    # A submit is one request, like any other.
    await enforce_rpm(user, await crud.get_user_quota(db, user.id), api_key, model)

    # ── Per-user concurrency (fairness on a one-render-at-a-time GPU) ──
    active = await crud.count_active_video_jobs_for_user(db, user.id)
    if active >= max_per_user:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"You already have {active} video job(s) in progress "
                f"(limit {max_per_user}). Wait for one to finish."
            ),
        )

    # ── Per-user storage cap (soft): block new renders once at/over the cap.
    # Output size isn't known until rendered, so this gates on CURRENT usage —
    # a single in-flight clip may push slightly over, then the next submit is
    # blocked until the user deletes videos to free space.
    cap_gb = int(await crud.get_config_json(db, "vid.user_storage_cap_gb", 50))
    if cap_gb > 0:
        used = await crud.get_user_video_storage_bytes(db, user.id)
        cap_bytes = cap_gb * 1024 * 1024 * 1024
        if used >= cap_bytes:
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail=(
                    f"Video storage cap reached ({used / 1024**3:.1f} GB of {cap_gb} GB used). "
                    "Delete some videos to free space, then try again."
                ),
            )

    # ── Quota reservation (charge up front; refunded if the render fails/cancels).
    # Video bypasses InferenceService, so it enforces quota here, mirroring
    # _check_quota's DB-tokens model. Reserving (not just checking) is what
    # actually bounds spend across concurrent submissions.
    cost = await crud.compute_video_token_cost(db, seconds=float(seconds), quality=quality, size=size)
    if not await crud.reserve_video_tokens(db, user, cost):
        quota = await crud.get_user_quota(db, user.id)  # the reservation may have started a new period
        raise token_quota_exceeded(
            quota, effective_token_budget(user, quota), needed=cost,
            detail=f"Insufficient token quota for this video (needs ~{cost:,} tokens).",
        )

    # ── Persist: audit request → one-shot project → job → shot ───
    audit = await crud.create_request(
        db=db,
        user_id=user.id,
        api_key_id=api_key.id,
        endpoint=endpoint,
        model=model,
        modality=Modality.VIDEO_GENERATION,
        prompt=prompt,
        parameters={"size": size, "seconds": seconds, "fps": fps, "quality": quality},
        client_ip=client_ip,
        user_agent=user_agent,
    )
    project = await crud.create_video_project(
        db=db,
        user_id=user.id,
        model=model,
        size=size,
        fps=fps,
        quality=quality,
        style_prompt=None,
    )
    job = await crud.create_video_job(
        db=db,
        job_uuid=job_uuid,
        project_id=project.id,
        user_id=user.id,
        api_key_id=api_key.id,
        request_id=audit.id,
        shots_total=1,
        callback_url=body.get("callback_url"),
    )
    job.token_equivalent = cost  # the reserved amount (refunded on fail/cancel)
    # Optional start/end conditioning images — must be assets owned by this user.
    async def _resolve_ref(aid):
        if aid in (None, ""):
            return None
        asset = await crud.get_video_asset(db, int(aid))
        if not asset or asset.user_id != user.id:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid image asset id")
        return asset.id

    first_frame = await _resolve_ref(body.get("start_image_asset_id"))
    last_frame = await _resolve_ref(body.get("end_image_asset_id"))

    # Randomize the seed when the client omits it (docs promise "random"; the
    # worker's fallback was a FIXED 42, making same-prompt renders byte-identical
    # — a second take required editing the prompt). Persisting it here keeps
    # renders reproducible: it is echoed on the job object and retries of the
    # shot reuse the stored value.
    seed = body.get("seed")
    if seed is None:
        seed = secrets.randbelow(2**31)

    shot = await crud.create_video_shot(
        db=db,
        job_id=job.id,
        shot_index=0,
        seconds=float(seconds),
        prompt=prompt,
        seed=seed,
        first_frame_asset_id=first_frame,
        last_frame_asset_id=last_frame,
    )
    await db.commit()
    # Sync the reservation to Redis post-commit (the documented quota pattern).
    await crud.incr_quota_redis(user.id, cost)
    # expire_on_commit may have expired these; reload before serializing.
    await db.refresh(job)
    await db.refresh(project)
    await db.refresh(shot)

    logger.info("video_job_created", job_uuid=job_uuid, model=model, size=size, seconds=seconds)
    return _job_to_dict(job, project, shot)


@router.post("/videos", status_code=status.HTTP_202_ACCEPTED)
async def create_video(
    request: Request,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Create a text-to-video job. Returns 202 with the job object immediately —
    never the video. The runner renders it asynchronously."""
    user, api_key = auth
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid JSON body")
    return await submit_video_job(
        db, user, api_key, body,
        client_ip=await _client_ip(request),
        user_agent=request.headers.get("user-agent"),
    )


# NOTE: declared before /videos/{video_id} so the path param can't swallow "assets".
@router.post("/videos/assets", status_code=status.HTTP_201_CREATED)
async def create_video_asset(
    request: Request,
    image: UploadFile = File(...),
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Upload a reference image and get back an asset id to use as a video
    conditioning keyframe (``start_image_asset_id`` / ``end_image_asset_id`` on
    ``POST /v1/videos``). This is the API-side equivalent of the dashboard's
    image upload — without it, image-guided video isn't possible over the API,
    since the create path takes asset ids, not raw images."""
    import hashlib

    from backend.app.db.models import VideoAssetKind
    from backend.app.settings import get_settings

    user, _ = auth
    if not await crud.get_config_json(db, "vid.enabled", True):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Video generation is currently disabled",
        )
    if not user.video_generation_enabled:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Video generation is not enabled for your account. Contact an administrator.",
        )

    ct = (image.content_type or "").lower()
    if not ct.startswith("image/"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="'image' must be an image file")
    data = await image.read()
    max_bytes = int(await crud.get_config_json(db, "vid.max_image_upload_mb", 10)) * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"image exceeds {max_bytes // 1024 // 1024}MB",
        )

    # Per-user storage cap (reference images count toward it).
    cap_gb = int(await crud.get_config_json(db, "vid.user_storage_cap_gb", 50))
    if cap_gb > 0:
        used = await crud.get_user_video_storage_bytes(db, user.id)
        if used + len(data) > cap_gb * 1024 * 1024 * 1024:
            raise HTTPException(
                status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
                detail=(
                    f"Video storage cap reached ({used / 1024**3:.1f} GB of {cap_gb} GB used). "
                    "Delete some videos to free space."
                ),
            )

    sha = hashlib.sha256(data).hexdigest()
    ext = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}.get(ct, "png")
    ref_dir = os.path.join(get_settings().video_storage_path, str(user.id), "refs")
    os.makedirs(ref_dir, exist_ok=True)
    path = os.path.join(ref_dir, f"{sha}.{ext}")
    with open(path, "wb") as fh:
        fh.write(data)

    asset = await crud.create_video_asset(
        db, user_id=user.id, kind=VideoAssetKind.REFERENCE,
        storage_path=path, content_type=ct, sha256=sha, size_bytes=len(data),
    )
    await db.commit()
    return {
        "id": asset.id,
        "object": "video.asset",
        "kind": "reference",
        "content_type": ct,
        "size_bytes": len(data),
    }


@router.get("/videos")
async def list_videos(
    status_filter: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """List the caller's video jobs, newest first."""
    user, _ = auth
    jobs, total = await crud.list_video_jobs(
        db, user.id, status=status_filter, limit=limit, offset=offset
    )
    return {"object": "list", "data": [_job_to_dict(j) for j in jobs], "total": total}


@router.get("/videos/{video_id}")
async def get_video(
    video_id: str,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Poll a single job. 404 (never 403) for another user's id — no existence leak.

    Echoes model/size/fps/quality (project) and seed/seconds/asset ids (shot) on
    every poll, not just on create.
    """
    user, _ = auth
    job = await crud.get_video_job_by_uuid(db, video_id, user_id=user.id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    project = await crud.get_video_project(db, job.project_id)
    shots = await crud.get_video_shots(db, job.id)
    return _job_to_dict(job, project, shots[0] if shots else None)


@router.delete("/videos/{video_id}")
async def cancel_video(
    video_id: str,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Cancel a running job (propagated to the worker by the runner), or DELETE a
    terminal one — removing its rows + artifact files and reclaiming the storage
    it counted against the per-user cap. Returns {deleted: true} for a delete."""
    user, _ = auth
    job = await crud.get_video_job_by_uuid(db, video_id, user_id=user.id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    terminal = {VideoJobStatus.COMPLETED, VideoJobStatus.FAILED, VideoJobStatus.CANCELLED}
    if job.status in terminal:
        paths = await crud.delete_video_job(db, job)
        for p in paths:
            try:
                if p and os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass
        return {"id": video_id, "object": "video", "deleted": True}

    # Still running/queued → request cancellation (runner propagates + refunds).
    await crud.request_cancel_video_job(db, job)
    await db.commit()
    await db.refresh(job)
    return _job_to_dict(job)


@router.get("/videos/{video_id}/content")
async def get_video_content(
    video_id: str,
    db: AsyncSession = Depends(get_async_db),
    auth: Tuple[User, ApiKey] = Depends(authenticate_request),
):
    """Stream the rendered MP4 from disk. FileResponse (starlette) serves
    Accept-Ranges + 206 partial content so browser <video> scrubbing works —
    it streams the file rather than loading it into memory (unlike the images
    path, which does not scale past a few MB)."""
    user, _ = auth
    job = await crud.get_video_job_by_uuid(db, video_id, user_id=user.id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    if job.output_asset_id is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Video is not ready yet")

    asset = await crud.get_video_asset(db, job.output_asset_id)
    if not asset:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Video file not found on disk"
        )
    # Reconstruct the served path from Snyk-clean components only — the config
    # root, the integer user id, and os.path.basename() of the id — so no stored
    # path string reaches FileResponse. Layout: <root>/<user_id>/<vid-uuid>.mp4.
    safe_path = os.path.join(
        get_settings().video_storage_path, str(user.id), f"{os.path.basename(video_id)}.mp4"
    )
    if not os.path.exists(safe_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Video file not found on disk"
        )
    return FileResponse(
        safe_path,
        media_type=asset.content_type or "video/mp4",
        filename=f"{os.path.basename(video_id)}.mp4",
        headers={"Cache-Control": "private, max-age=86400"},
    )
