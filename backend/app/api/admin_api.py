############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# admin_api.py: Administrative API endpoints for management
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Admin API endpoints."""

import asyncio
import json
import uuid
from datetime import datetime, timezone
from typing import Annotated, Any, Dict, List, Optional

import httpx

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import Request

from backend.app.api.auth import require_admin, require_admin_or_session, require_admin_read, require_admin_read_or_session
from backend.app.core.scheduler.policy import get_scheduler
from backend.app.core.telemetry.registry import get_registry
from backend.app.core.group_assignment import MODES, AssignmentError, StaleRevision
from backend.app.core.quota_budget import effective_token_budget
from backend.app.core.rpm_limits import MAX_RPM, aggregate_rpm, load_rpm_settings
from backend.app.core.server_answers import (
    BadAnswer,
    answer_lines,
    answer_start,
    error_text,
    fetch,
    number,
    server_client,
    text,
)
from backend.app.core.server_keys import REFUSED
from backend.app.db import crud
from backend.app.db.models import ApiKeyStatus, BackendEngine, BackendStatus, Group, RequestStatus, User, UserRole
from backend.app.db.session import get_async_db, get_async_db_context
from backend.app.logging_config import get_logger
from backend.app.security.api_keys import generate_api_key
from backend.app.security.password_hash import hash_password
from backend.app.services import group_assignment, server_key_check
from backend.app.settings import get_settings

logger = get_logger(__name__)
router = APIRouter()


def _get_client_ip(request: Request) -> Optional[str]:
    """Extract the real client IP from proxy headers."""
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    return request.client.host if request.client else None


# In-memory pull job tracking (replaces sidecar-based tracking)
_pull_jobs: Dict[str, dict] = {}

MAX_ERROR_CHARS = 500  # of what an Ollama server says about a pull or a delete
MAX_PULL_SECONDS = 24 * 3600.0  # for one attempt; the largest models take hours


async def _refresh_node_ollama_backends(node_id: Optional[int]) -> None:
    """Refresh all Ollama backends on a node (shared models folder)."""
    if node_id is None:
        return
    registry = get_registry()
    from backend.app.db.session import AsyncSessionLocal
    async with AsyncSessionLocal() as db:
        from backend.app.db.models import Backend as BackendModel
        from sqlalchemy import select
        result = await db.execute(
            select(BackendModel.id).where(
                BackendModel.node_id == node_id,
                BackendModel.engine == BackendEngine.OLLAMA,
            )
        )
        backend_ids = [row[0] for row in result.all()]
    for bid in backend_ids:
        await registry.refresh_backend(bid)
    logger.info("refreshed_node_backends", node_id=node_id, backend_ids=backend_ids)


async def _run_ollama_pull(job_id: str, ollama_url: str, model: str, node_id: Optional[int] = None) -> None:
    """Stream an Ollama pull and update job progress in-memory.

    Retries up to 3 times with exponential backoff on transient failures
    (network errors, DNS resolution, HTTP errors).
    """
    import asyncio as _asyncio

    job = _pull_jobs[job_id]
    max_attempts = 3
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        try:
            # Reset status for retry
            job["status"] = "pulling"
            if attempt > 1:
                job["progress"] = {"status": f"Retry {attempt}/{max_attempts}..."}
                logger.info(
                    "ollama_pull_retry",
                    job_id=job_id, model=model, attempt=attempt,
                )

            async with (
                asyncio.timeout(MAX_PULL_SECONDS),
                server_client(timeout=httpx.Timeout(10.0, read=600.0)) as client,
            ):
                async with client.stream(
                    "POST",
                    f"{ollama_url}/api/pull",
                    json={"name": model, "stream": True},
                ) as resp:
                    if resp.status_code != 200:
                        said = text(await answer_start(resp, timeout=15.0), MAX_ERROR_CHARS)
                        last_error = f"Ollama returned {resp.status_code}: {said or 'no reason given'}"
                        raise _PullRetryable(last_error)

                    async for line in answer_lines(resp):
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(data, dict):
                            continue

                        job["progress"] = {
                            "status": text(data.get("status"), MAX_ERROR_CHARS) or "",
                            "digest": text(data.get("digest"), 100) or "",
                            "total": number(data.get("total"), 0, 2**53) or 0,
                            "completed": number(data.get("completed"), 0, 2**53) or 0,
                        }

                        # Ollama may return an error in the stream
                        if data.get("error"):
                            last_error = text(str(data["error"]), MAX_ERROR_CHARS) or "unknown error"
                            raise _PullRetryable(last_error)

                        if data.get("status") == "success":
                            job["status"] = "success"
                            job["completed_at"] = datetime.now(timezone.utc).isoformat()
                            await _refresh_node_ollama_backends(node_id)
                            return

            # Stream ended without explicit success — treat as success
            if job["status"] == "pulling":
                job["status"] = "success"
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                await _refresh_node_ollama_backends(node_id)
            return

        except Exception as exc:
            last_error = last_error or error_text(exc)
            if attempt < max_attempts:
                delay = 2 ** attempt  # 2s, 4s
                logger.warning(
                    "ollama_pull_attempt_failed",
                    job_id=job_id, model=model, attempt=attempt,
                    error=last_error, retry_in=delay,
                )
                job["progress"] = {"status": f"Failed (attempt {attempt}/{max_attempts}), retrying in {delay}s..."}
                await _asyncio.sleep(delay)
                last_error = ""
            else:
                job["status"] = "error"
                job["error"] = f"{last_error} (after {max_attempts} attempts)"
                job["completed_at"] = datetime.now(timezone.utc).isoformat()
                logger.error(
                    "ollama_pull_failed",
                    job_id=job_id, model=model,
                    error=last_error, attempts=max_attempts,
                )


class _PullRetryable(Exception):
    """Raised to trigger retry logic in _run_ollama_pull."""
    pass


# Request/Response models
# A line end from a file would make every request with the key fail.
_Key = Annotated[str, StringConstraints(strip_whitespace=True)]


class NodeRegisterRequest(BaseModel):
    """Request to register a new node."""
    name: str = Field(..., min_length=1, max_length=100)
    hostname: Optional[str] = None
    sidecar_url: Optional[str] = None
    server_key: Optional[_Key] = None
    sidecar_key: Optional[_Key] = None


class NodeResponse(BaseModel):
    """Node information response."""
    id: int
    name: str
    hostname: Optional[str]
    sidecar_url: Optional[str]
    server_key_set: bool = False
    sidecar_key_set: bool = False
    status: str
    gpu_count: Optional[int]
    driver_version: Optional[str]
    cuda_version: Optional[str]
    sidecar_version: Optional[str] = None

    class Config:
        from_attributes = True

    @classmethod
    def of(cls, node: Any) -> "NodeResponse":
        return cls(
            id=node.id,
            name=node.name,
            hostname=node.hostname,
            sidecar_url=node.sidecar_url,
            server_key_set=bool(node.server_key),
            sidecar_key_set=bool(node.sidecar_key),
            status=node.status.value,
            gpu_count=node.gpu_count,
            driver_version=node.driver_version,
            cuda_version=node.cuda_version,
            sidecar_version=node.sidecar_version,
        )


class BackendRegisterRequest(BaseModel):
    """Request to register a new backend."""
    name: str = Field(..., min_length=1, max_length=100)
    url: str = Field(..., min_length=1)
    engine: BackendEngine
    max_concurrent: int = Field(default=4, ge=1)
    gpu_memory_gb: Optional[float] = None
    gpu_type: Optional[str] = None
    node_id: Optional[int] = None
    gpu_indices: Optional[List[int]] = None
    upsert: bool = Field(
        default=False,
        description="If true, update an existing backend with the same name or URL "
        "instead of returning 409 (idempotent re-registration for installers).",
    )


class BackendResponse(BaseModel):
    """Backend information response."""
    id: int
    name: str
    url: str
    engine: str
    status: str
    max_concurrent: int
    current_concurrent: int
    gpu_memory_gb: Optional[float]
    gpu_type: Optional[str]
    node_id: Optional[int]
    node_name: Optional[str]
    gpu_indices: Optional[List[int]]
    version: Optional[str]
    last_health_check: Optional[datetime]

    class Config:
        from_attributes = True


class BackendUpdateRequest(BaseModel):
    """Request to update an existing backend. Only provided fields are changed."""
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    url: Optional[str] = Field(None, min_length=1)
    engine: Optional[BackendEngine] = None
    max_concurrent: Optional[int] = Field(None, ge=1)
    gpu_memory_gb: Optional[float] = None
    gpu_type: Optional[str] = None
    priority: Optional[int] = None
    node_id: Optional[int] = None
    gpu_indices: Optional[List[int]] = None


class NodeUpdateRequest(BaseModel):
    """Request to update an existing node. Only provided fields are changed."""
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    hostname: Optional[str] = None
    sidecar_url: Optional[str] = None
    server_key: Optional[_Key] = None
    sidecar_key: Optional[_Key] = None


class QueueStats(BaseModel):
    """Queue statistics."""
    total: int
    by_user: Dict[int, int]
    by_model: Dict[str, int]
    average_wait_seconds: float


class AuditSearchRequest(BaseModel):
    """Audit log search parameters."""
    user_id: Optional[int] = None
    model: Optional[str] = None
    status: Optional[RequestStatus] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    search_text: Optional[str] = None
    skip: int = 0
    limit: int = 100


class AuditRecord(BaseModel):
    """Audit record response."""
    id: int
    request_uuid: str
    user_id: int
    endpoint: str
    model: str
    status: str
    is_streaming: bool
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_time_ms: Optional[int]
    created_at: datetime
    backend_id: Optional[int]

    class Config:
        from_attributes = True


# Backend Management
@router.post("/backends/register", response_model=BackendResponse)
async def register_backend(
    http_request: Request,
    request: BackendRegisterRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """
    Register a new backend server.

    Requires admin role.
    """
    existing = await crud.get_backend_by_name(db, request.name)
    existing_url = await crud.get_backend_by_url(db, request.url)
    registry = get_registry()

    # Idempotent re-registration: with upsert, update the matching backend in
    # place (registry.update_backend reconciles the adapter/node mapping) instead
    # of a 409. Without upsert, duplicates conflict as before.
    upsert_target = (existing or existing_url) if request.upsert else None
    if upsert_target is not None:
        backend = await registry.update_backend(
            upsert_target.id,
            name=request.name,
            url=request.url,
            engine=request.engine,
            max_concurrent=request.max_concurrent,
            gpu_memory_gb=request.gpu_memory_gb,
            gpu_type=request.gpu_type,
            node_id=request.node_id,
            gpu_indices=request.gpu_indices,
        )
        audit_action = "backend.upsert"
    else:
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Backend with name '{request.name}' already exists",
            )
        if existing_url:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Backend with URL '{request.url}' already exists (registered as '{existing_url.name}')",
            )
        backend = await registry.register_backend(
            name=request.name,
            url=request.url,
            engine=request.engine,
            max_concurrent=request.max_concurrent,
            gpu_memory_gb=request.gpu_memory_gb,
            gpu_type=request.gpu_type,
            node_id=request.node_id,
            gpu_indices=request.gpu_indices,
        )
        audit_action = "backend.register"

    # Resolve node name
    node_name = None
    if backend.node_id:
        node = await crud.get_node_by_id(db, backend.node_id)
        if node:
            node_name = node.name

    logger.info(
        "backend_registered_by_admin",
        admin_id=admin.id,
        backend_id=backend.id,
        name=backend.name,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action=audit_action,
            entity_type="backend",
            entity_id=str(backend.id),
            after_value={"name": backend.name, "url": backend.url, "engine": backend.engine.value, "max_concurrent": backend.max_concurrent, "node_id": backend.node_id},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return BackendResponse(
        id=backend.id,
        name=backend.name,
        url=backend.url,
        engine=backend.engine.value,
        status=backend.status.value,
        max_concurrent=backend.max_concurrent,
        current_concurrent=backend.current_concurrent,
        gpu_memory_gb=backend.gpu_memory_gb,
        gpu_type=backend.gpu_type,
        node_id=backend.node_id,
        node_name=node_name,
        gpu_indices=backend.gpu_indices,
        version=backend.version,
        last_health_check=backend.last_health_check,
    )


@router.post("/backends/{backend_id}/disable")
async def disable_backend(
    backend_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Disable a backend."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Backend not found",
        )

    registry = get_registry()
    await registry.disable_backend(backend_id)

    logger.info(
        "backend_disabled",
        admin_id=admin.id,
        backend_id=backend_id,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="backend.disable",
            entity_type="backend",
            entity_id=str(backend_id),
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {"status": "disabled", "backend_id": backend_id}


@router.post("/backends/{backend_id}/enable")
async def enable_backend(
    backend_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Enable a previously disabled backend."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Backend not found",
        )

    registry = get_registry()
    await registry.enable_backend(backend_id)

    logger.info(
        "backend_enabled",
        admin_id=admin.id,
        backend_id=backend_id,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="backend.enable",
            entity_type="backend",
            entity_id=str(backend_id),
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {"status": "enabled", "backend_id": backend_id}


@router.post("/backends/{backend_id}/refresh")
async def refresh_backend(
    backend_id: int,
    http_request: Request,
    admin: User = Depends(require_admin_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Force refresh capabilities for a backend."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Backend not found",
        )

    registry = get_registry()
    success = await registry.refresh_backend(backend_id)

    if success:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db,
                user_id=admin.id,
                action="backend.refresh",
                entity_type="backend",
                entity_id=str(backend_id),
                ip_address=_get_client_ip(http_request),
            )
            await audit_db.commit()
        return {"status": "refreshed", "backend_id": backend_id}
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to refresh backend",
        )


# Ollama Model Management (direct pull/delete — bypasses sidecar)
class OllamaPullRequest(BaseModel):
    """Request to pull a model to an Ollama backend."""
    model: str = Field(..., min_length=1)


class OllamaDeleteRequest(BaseModel):
    """Request to delete a model from an Ollama backend."""
    model: str = Field(..., min_length=1)


@router.post("/backends/{backend_id}/ollama/pull")
async def ollama_pull(
    backend_id: int,
    http_request: Request,
    request: OllamaPullRequest,
    admin: User = Depends(require_admin_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Start pulling a model to an Ollama backend (direct call, no sidecar)."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Backend not found")
    if backend.engine != BackendEngine.OLLAMA:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Backend is not an Ollama engine")
    if not backend.url:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Backend has no URL configured")

    job_id = str(uuid.uuid4())
    _pull_jobs[job_id] = {
        "job_id": job_id,
        "model": request.model,
        "ollama_url": backend.url,
        "status": "pulling",
        "progress": {},
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
    }

    asyncio.create_task(_run_ollama_pull(job_id, backend.url, request.model, backend.node_id))

    logger.info(
        "ollama_pull_started",
        admin_id=admin.id,
        backend_id=backend_id,
        model=request.model,
        job_id=job_id,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="ollama.pull",
            entity_type="backend",
            entity_id=str(backend_id),
            after_value={"model": request.model, "job_id": job_id},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {"job_id": job_id, "status": "pulling"}


@router.get("/backends/{backend_id}/ollama/pull/{job_id}")
async def ollama_pull_status(
    backend_id: int,
    job_id: str,
    admin: User = Depends(require_admin_read_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Poll progress of an Ollama model pull (in-memory lookup)."""
    job = _pull_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pull job not found")

    return job


@router.post("/backends/{backend_id}/ollama/delete")
async def ollama_delete(
    backend_id: int,
    http_request: Request,
    request: OllamaDeleteRequest,
    admin: User = Depends(require_admin_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a model from an Ollama backend (direct call, no sidecar)."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Backend not found")
    if backend.engine != BackendEngine.OLLAMA:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Backend is not an Ollama engine")
    if not backend.url:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Backend has no URL configured")

    try:
        async with server_client() as client:
            resp = await fetch(
                client, "DELETE", f"{backend.url}/api/delete", json={"name": request.model}, timeout=120.0
            )
            said = "" if resp.status_code == 200 else text(resp.text(), MAX_ERROR_CHARS)
    except (httpx.RequestError, TimeoutError, BadAnswer) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to reach Ollama at {backend.url}: {error_text(exc)}",
        )

    if resp.status_code == 404:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found on this backend")
    if resp.status_code != 200:
        # 401 or 403 is about MindRouter's key, not the caller's.
        code = status.HTTP_502_BAD_GATEWAY if resp.status_code in REFUSED else resp.status_code
        raise HTTPException(status_code=code, detail=f"Ollama delete failed: {said or 'no reason given'}")

    # Refresh all Ollama backends on this node (they share a models folder)
    await _refresh_node_ollama_backends(backend.node_id)

    logger.info(
        "ollama_model_deleted",
        admin_id=admin.id,
        backend_id=backend_id,
        model=request.model,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="ollama.delete",
            entity_type="backend",
            entity_id=str(backend_id),
            before_value={"model": request.model},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {"status": "success", "model": request.model}


@router.get("/backends", response_model=List[BackendResponse])
async def list_backends(
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List all backends."""
    backends = await crud.get_all_backends(db)

    return [
        BackendResponse(
            id=b.id,
            name=b.name,
            url=b.url,
            engine=b.engine.value,
            status=b.status.value,
            max_concurrent=b.max_concurrent,
            current_concurrent=b.current_concurrent,
            gpu_memory_gb=b.gpu_memory_gb,
            gpu_type=b.gpu_type,
            node_id=b.node_id,
            node_name=b.node.name if b.node else None,
            gpu_indices=b.gpu_indices,
            version=b.version,
            last_health_check=b.last_health_check,
        )
        for b in backends
    ]


@router.patch("/backends/{backend_id}", response_model=BackendResponse)
async def update_backend(
    backend_id: int,
    http_request: Request,
    request: BackendUpdateRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Update an existing backend. Only provided fields are changed."""
    backend = await crud.get_backend_by_id(db, backend_id)
    if not backend:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Backend not found",
        )

    # Build kwargs from the request, only including explicitly set fields
    raw = request.model_dump(exclude_unset=True)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fields to update",
        )

    # Determine which fields to explicitly clear (set to null in JSON)
    all_fields = request.model_dump()
    clear_fields = [k for k in raw if all_fields[k] is None]
    kwargs = {k: v for k, v in raw.items() if v is not None}
    if clear_fields:
        kwargs["_clear_fields"] = clear_fields

    registry = get_registry()
    try:
        updated = await registry.update_backend(backend_id, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        error_msg = str(e).lower()
        if "duplicate" in error_msg or "unique" in error_msg:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Unique constraint violation: {e}",
            )
        raise

    logger.info(
        "backend_updated_by_admin",
        admin_id=admin.id,
        backend_id=backend_id,
        fields=list(raw.keys()),
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="backend.update",
            entity_type="backend",
            entity_id=str(backend_id),
            after_value=raw,
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return BackendResponse(
        id=updated.id,
        name=updated.name,
        url=updated.url,
        engine=updated.engine.value,
        status=updated.status.value,
        max_concurrent=updated.max_concurrent,
        current_concurrent=updated.current_concurrent,
        gpu_memory_gb=updated.gpu_memory_gb,
        gpu_type=updated.gpu_type,
        node_id=updated.node_id,
        node_name=updated.node.name if updated.node else None,
        gpu_indices=updated.gpu_indices,
        version=updated.version,
        last_health_check=updated.last_health_check,
    )


@router.patch("/nodes/{node_id}", response_model=NodeResponse)
async def update_node(
    node_id: int,
    http_request: Request,
    request: NodeUpdateRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Update an existing node. Only provided fields are changed."""
    node = await crud.get_node_by_id(db, node_id)
    if not node:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Node not found",
        )

    raw = request.model_dump(exclude_unset=True)
    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fields to update",
        )

    all_fields = request.model_dump()
    clear_fields = [k for k in raw if all_fields[k] is None]
    kwargs = {k: v for k, v in raw.items() if v is not None}
    if clear_fields:
        kwargs["_clear_fields"] = clear_fields

    await _check_key_change(db, node, kwargs)

    registry = get_registry()
    try:
        updated = await registry.update_node(node_id, **kwargs)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except Exception as e:
        error_msg = str(e).lower()
        if "duplicate" in error_msg or "unique" in error_msg:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Unique constraint violation: {e}",
            )
        raise

    logger.info(
        "node_updated_by_admin",
        admin_id=admin.id,
        node_id=node_id,
        fields=list(raw.keys()),
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="node.update",
            entity_type="node",
            entity_id=str(node_id),
            after_value=raw,
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return NodeResponse.of(updated)


# Node Management
async def _check_key_change(db: AsyncSession, node: Any, changes: dict) -> None:
    try:
        await server_key_check.check_change(db, node, changes)
    except server_key_check.KeyNotSaved as e:
        raise HTTPException(status_code=e.status_code, detail=str(e))


@router.post("/nodes/register", response_model=NodeResponse)
async def register_node(
    http_request: Request,
    request: NodeRegisterRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Register a new physical node."""
    existing = await crud.get_node_by_name(db, request.name)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Node with name '{request.name}' already exists",
        )

    await _check_key_change(db, None, {"server_key": request.server_key})

    registry = get_registry()
    node = await registry.register_node(
        name=request.name,
        hostname=request.hostname,
        sidecar_url=request.sidecar_url,
        sidecar_key=request.sidecar_key,
        server_key=request.server_key,
    )

    logger.info(
        "node_registered_by_admin",
        admin_id=admin.id,
        node_id=node.id,
        name=node.name,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="node.register",
            entity_type="node",
            entity_id=str(node.id),
            after_value={"name": node.name, "hostname": node.hostname, "sidecar_url": node.sidecar_url},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return NodeResponse.of(node)


@router.get("/nodes", response_model=List[NodeResponse])
async def list_nodes(
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List all nodes."""
    nodes = await crud.get_all_nodes(db)
    return [NodeResponse.of(n) for n in nodes]


@router.post("/nodes/{node_id}/check-key")
async def check_node_key(
    node_id: int,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Ask every address of a node whether it lets MindRouter in, and whether it
    also answers without the key."""
    node = await crud.get_node_by_id(db, node_id)
    if not node:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Node not found",
        )
    return {
        "server_key_set": bool(node.server_key),
        "addresses": await server_key_check.check(db, node),
    }


@router.delete("/nodes/{node_id}")
async def delete_node(
    node_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a node (fails if backends still reference it)."""
    node = await crud.get_node_by_id(db, node_id)
    if not node:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Node not found",
        )

    registry = get_registry()
    removed = await registry.remove_node(node_id)
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete node with active backends. Remove backends first.",
        )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="node.delete",
            entity_type="node",
            entity_id=str(node_id),
            before_value={"name": node.name, "hostname": node.hostname},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {"status": "deleted", "node_id": node_id}


@router.post("/nodes/{node_id}/refresh")
async def refresh_node(
    node_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Force refresh sidecar data for a node."""
    node = await crud.get_node_by_id(db, node_id)
    if not node:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Node not found",
        )

    registry = get_registry()
    success = await registry.refresh_node(node_id)
    if success:
        async with get_async_db_context() as audit_db:
            await crud.log_admin_action(
                audit_db,
                user_id=admin.id,
                action="node.refresh",
                entity_type="node",
                entity_id=str(node_id),
                ip_address=_get_client_ip(http_request),
            )
            await audit_db.commit()
        return {"status": "refreshed", "node_id": node_id}
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Node has no sidecar configured",
        )


# Queue Management
@router.get("/queue")
async def get_queue(
    admin: User = Depends(require_admin_read()),
):
    """Get scheduler queue statistics."""
    scheduler = get_scheduler()
    stats = await scheduler.get_stats()

    return {
        "queue": stats["queue"],
        "fair_share": stats["fair_share"],
        "backend_queues": stats.get("backend_queues", {}),
    }


async def _add_decision_capacity(db: AsyncSession, capacity_by_model: Dict[str, Any]) -> None:
    """Count decision servers (e.g. Clef) and extraction servers (Clairic)
    under the model name callers use, every registered copy of each.

    A ``decision`` or ``extract`` backend has no model rows: /v1/systemone and
    /v1/systemone/extract reach it through ``decisions.upstreams`` /
    ``extract.upstreams`` (an entry's url and its replicas), matched to the
    backend by URL, so the models join above never sees it and the model would
    show "No backends"."""
    from sqlalchemy import select

    from backend.app.core.telemetry.registry import normalize_server_url
    from backend.app.db.models import Backend
    from backend.app.services.decisions.upstream import parse_upstreams
    from backend.app.services.extract.upstream import parse_extract_upstreams

    settings = (
        ("decisions.upstreams", parse_upstreams, BackendEngine.DECISION),
        ("extract.upstreams", parse_extract_upstreams, BackendEngine.EXTRACT),
    )
    for key, parse, engine in settings:
        upstreams, _ = parse(await crud.get_config_json(db, key, {}))
        if not upstreams:
            continue
        rows = (
            await db.execute(
                select(Backend.name, Backend.url, Backend.status, Backend.max_concurrent,
                       Backend.current_concurrent)
                .where(Backend.engine == engine, Backend.status != BackendStatus.DISABLED)
                .order_by(Backend.name)
            )
        ).all()
        for name, upstream in upstreams.items():
            for url, _api_key in upstream.servers:
                wanted = normalize_server_url(url)
                matches = [row for row in rows if normalize_server_url(row.url or "") == wanted]
                if not matches:
                    continue
                # A URL is one server: two rows with the same URL are the same
                # machine registered twice, not twice the capacity. Show one, healthy first.
                row = next((r for r in matches if getattr(r.status, "value", r.status) == "healthy"), matches[0])
                status_value = getattr(row.status, "value", row.status)
                entry = capacity_by_model.setdefault(
                    name, {"backends": [], "total_max_concurrent": 0, "healthy_backends": 0}
                )
                entry["backends"].append(
                    {
                        "name": row.name,
                        "status": status_value,
                        "max_concurrent": row.max_concurrent,
                        "current_concurrent": row.current_concurrent,
                    }
                )
                entry["total_max_concurrent"] += row.max_concurrent or 0
                if status_value == "healthy":
                    entry["healthy_backends"] += 1


@router.get("/queue/monitor")
async def get_queue_monitor(
    window: int = Query(5, description="Time window in minutes (5, 60, or 1440)"),
    admin: User = Depends(require_admin_read_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Queue monitor with capacity and completion stats by model/user."""
    from datetime import timedelta

    from sqlalchemy import text

    cutoff = datetime.now(timezone.utc) - timedelta(minutes=window)

    # 1. Currently queued requests by model
    queued_rows = (
        await db.execute(
            text(
                "SELECT r.model, COUNT(*) as queued, "
                "MIN(r.queued_at) as oldest, MAX(r.queued_at) as newest "
                "FROM requests r WHERE r.status = 'queued' "
                "GROUP BY r.model ORDER BY queued DESC"
            )
        )
    ).fetchall()

    # 2. Backend capacity per model (deduplicated)
    capacity_rows = (
        await db.execute(
            text(
                "SELECT m.name as model, b.name as backend, b.status, "
                "b.max_concurrent, b.current_concurrent "
                "FROM models m JOIN backends b ON m.backend_id = b.id "
                "WHERE b.status NOT IN ('disabled') "
                "ORDER BY m.name, b.name"
            )
        )
    ).fetchall()

    # Build capacity summary per model
    capacity_by_model: Dict[str, Any] = {}
    for row in capacity_rows:
        model = row.model
        if model not in capacity_by_model:
            capacity_by_model[model] = {
                "backends": [],
                "total_max_concurrent": 0,
                "healthy_backends": 0,
            }
        capacity_by_model[model]["backends"].append(
            {
                "name": row.backend,
                "status": row.status,
                "max_concurrent": row.max_concurrent,
                "current_concurrent": row.current_concurrent,
            }
        )
        capacity_by_model[model]["total_max_concurrent"] += row.max_concurrent
        if row.status == "healthy":
            capacity_by_model[model]["healthy_backends"] += 1

    try:
        await _add_decision_capacity(db, capacity_by_model)
    except Exception as exc:  # extra detail; the rest of the monitor still answers
        logger.warning("queue_monitor_decision_capacity_failed", error=type(exc).__name__)

    # 3. Completion stats by model+user within window
    stats_rows = (
        await db.execute(
            text(
                "SELECT r.model, r.status, u.username, COUNT(*) as cnt, "
                "ROUND(MIN(r.total_time_ms)/1000.0, 1) as min_s, "
                "ROUND(AVG(r.total_time_ms)/1000.0, 1) as avg_s, "
                "ROUND(MAX(r.total_time_ms)/1000.0, 1) as max_s "
                "FROM requests r JOIN users u ON r.user_id = u.id "
                "WHERE r.created_at >= :cutoff "
                "GROUP BY r.model, r.status, u.username "
                "ORDER BY r.model, r.status, cnt DESC"
            ),
            {"cutoff": cutoff},
        )
    ).fetchall()

    # 4. Model-level summary within window
    model_summary_rows = (
        await db.execute(
            text(
                "SELECT r.model, r.status, COUNT(*) as cnt, "
                "ROUND(MIN(r.total_time_ms)/1000.0, 1) as min_s, "
                "ROUND(AVG(r.total_time_ms)/1000.0, 1) as avg_s, "
                "ROUND(MAX(r.total_time_ms)/1000.0, 1) as max_s "
                "FROM requests r "
                "WHERE r.created_at >= :cutoff "
                "GROUP BY r.model, r.status "
                "ORDER BY cnt DESC"
            ),
            {"cutoff": cutoff},
        )
    ).fetchall()

    return {
        "window_minutes": window,
        "queued": [
            {
                "model": r.model,
                "queued": r.queued,
                "oldest": r.oldest.isoformat() if r.oldest else None,
                "newest": r.newest.isoformat() if r.newest else None,
            }
            for r in queued_rows
        ],
        "capacity": capacity_by_model,
        "by_user": [
            {
                "model": r.model,
                "status": r.status,
                "username": r.username,
                "count": r.cnt,
                "min_s": float(r.min_s) if r.min_s is not None else None,
                "avg_s": float(r.avg_s) if r.avg_s is not None else None,
                "max_s": float(r.max_s) if r.max_s is not None else None,
            }
            for r in stats_rows
        ],
        "by_model": [
            {
                "model": r.model,
                "status": r.status,
                "count": r.cnt,
                "min_s": float(r.min_s) if r.min_s is not None else None,
                "avg_s": float(r.avg_s) if r.avg_s is not None else None,
                "max_s": float(r.max_s) if r.max_s is not None else None,
            }
            for r in model_summary_rows
        ],
    }


# Audit Search
@router.get("/audit/search")
async def search_audit(
    user_id: Optional[int] = Query(None),
    model: Optional[str] = Query(None),
    status: Optional[RequestStatus] = Query(None),
    start_date: Optional[datetime] = Query(None),
    end_date: Optional[datetime] = Query(None),
    search_text: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """
    Search audit logs.

    Supports filtering by user, model, status, date range, and text search.
    """
    requests, total = await crud.search_requests(
        db=db,
        user_id=user_id,
        model=model,
        status=status,
        start_date=start_date,
        end_date=end_date,
        search_text=search_text,
        # search_requests moved to keyset/page pagination (88c457b); translate
        # the endpoint's skip/limit contract: skip rounds down to a page boundary.
        page=(skip // limit) + 1,
        limit=limit,
    )

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "results": [
            {
                "id": r.id,
                "request_uuid": r.request_uuid,
                "user_id": r.user_id,
                "endpoint": r.endpoint,
                "model": r.model,
                "status": r.status.value,
                "is_streaming": r.is_streaming,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "total_time_ms": r.total_time_ms,
                "created_at": r.created_at.isoformat(),
                "backend_id": r.backend_id,
            }
            for r in requests
        ],
    }


@router.get("/audit/{request_id}")
async def get_audit_detail(
    request_id: int,
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """Get full details for an audit record including prompt and response."""
    from sqlalchemy import select
    from backend.app.db.models import Request, Response

    result = await db.execute(
        select(Request).where(Request.id == request_id)
    )
    request = result.scalar_one_or_none()

    if not request:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Request not found",
        )

    # Get response
    result = await db.execute(
        select(Response).where(Response.request_id == request_id)
    )
    response = result.scalar_one_or_none()

    return {
        "request": {
            "id": request.id,
            "request_uuid": request.request_uuid,
            "user_id": request.user_id,
            "api_key_id": request.api_key_id,
            "endpoint": request.endpoint,
            "model": request.model,
            "modality": request.modality.value,
            "is_streaming": request.is_streaming,
            "messages": request.messages,
            "prompt": request.prompt,
            "parameters": request.parameters,
            "response_format": request.response_format,
            "status": request.status.value,
            "backend_id": request.backend_id,
            "queued_at": request.queued_at.isoformat() if request.queued_at else None,
            "started_at": request.started_at.isoformat() if request.started_at else None,
            "completed_at": request.completed_at.isoformat() if request.completed_at else None,
            "queue_delay_ms": request.queue_delay_ms,
            "processing_time_ms": request.processing_time_ms,
            "total_time_ms": request.total_time_ms,
            "prompt_tokens": request.prompt_tokens,
            "completion_tokens": request.completion_tokens,
            "error_message": request.error_message,
            "client_ip": request.client_ip,
        },
        "response": {
            "content": response.content if response else None,
            "finish_reason": response.finish_reason if response else None,
            "chunk_count": response.chunk_count if response else 0,
            "structured_output_valid": response.structured_output_valid if response else None,
            "validation_errors": response.validation_errors if response else None,
        } if response else None,
    }


def _group_origin(user: User) -> dict:
    """Who chose the person's group. group_set_by: admin, rule, job_title, default, or null (not recorded)."""
    return {
        "group_set_by": user.group_set_by,
        "group_set_at": user.group_set_at.isoformat() if user.group_set_at else None,
        "pinned_group_id": user.pinned_group_id,
    }


# User Management
@router.get("/users")
async def list_users(
    group_id: Optional[int] = Query(None),
    search: Optional[str] = Query(None),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List all users with optional group filter and search."""
    users, total = await crud.get_users(db, skip=skip, limit=limit, group_id=group_id, search=search)

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "users": [
            {
                "id": u.id,
                "uuid": u.uuid,
                "username": u.username,
                "email": u.email,
                "full_name": u.full_name,
                "role": u.role.value,
                "group_id": u.group_id,
                "group_name": u.group.display_name if u.group else None,
                **_group_origin(u),
                "is_active": u.is_active,
                "created_at": u.created_at.isoformat(),
                "last_login_at": u.last_login_at.isoformat() if u.last_login_at else None,
            }
            for u in users
        ],
    }


# Quota Request Management
@router.get("/quota-requests")
async def list_quota_requests(
    status: Optional[str] = Query(None),
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List pending quota requests."""
    requests = await crud.get_pending_quota_requests(db)

    return {
        "requests": [
            {
                "id": r.id,
                "user_id": r.user_id,
                "requester_name": r.requester_name,
                "requester_email": r.requester_email,
                "affiliation": r.affiliation,
                "request_type": r.request_type,
                "justification": r.justification,
                "requested_tokens": r.requested_tokens,
                "status": r.status.value,
                "created_at": r.created_at.isoformat(),
            }
            for r in requests
        ]
    }


class QuotaReviewRequest(BaseModel):
    """Request to review a quota request."""
    approved: bool
    notes: Optional[str] = None
    granted_tokens: Optional[int] = None


@router.post("/quota-requests/{request_id}/review")
async def review_quota_request(
    request_id: int,
    http_request: Request,
    review: QuotaReviewRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Approve or deny a quota request."""
    from backend.app.db.models import QuotaRequestStatus

    # NB: named new_status, not status — the local previously shadowed
    # fastapi's `status` module, so the "not found" branch below evaluated
    # QuotaRequestStatus.APPROVED.HTTP_404_NOT_FOUND and raised AttributeError,
    # turning a missing request into a 500.
    new_status = QuotaRequestStatus.APPROVED if review.approved else QuotaRequestStatus.DENIED

    try:
        quota_request = await crud.review_quota_request(
            db=db,
            request_id=request_id,
            reviewer_id=admin.id,
            status=new_status,
            review_notes=review.notes,
            granted_tokens=review.granted_tokens,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from None

    if not quota_request:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Quota request not found",
        )

    logger.info(
        "quota_request_reviewed",
        admin_id=admin.id,
        request_id=request_id,
        approved=review.approved,
    )

    async with get_async_db_context() as audit_db:
        await crud.log_admin_action(
            audit_db,
            user_id=admin.id,
            action="quota.review",
            entity_type="quota_request",
            entity_id=str(request_id),
            after_value={"approved": review.approved, "notes": review.notes, "granted_tokens": review.granted_tokens},
            ip_address=_get_client_ip(http_request),
        )
        await audit_db.commit()

    return {
        "status": "reviewed",
        "approved": review.approved,
        "granted_tokens": (
            review.granted_tokens
            if review.granted_tokens is not None
            else quota_request.requested_tokens
        ) if review.approved else None,
    }


# User & API Key Provisioning
class CreateUserRequest(BaseModel):
    """Request to create a new user."""
    username: str = Field(..., min_length=1, max_length=100)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8)
    group_id: int
    role: UserRole = UserRole.STUDENT  # kept for backward compat during migration
    full_name: Optional[str] = None
    college: Optional[str] = None
    department: Optional[str] = None
    intended_use: Optional[str] = None


class CreateUserResponse(BaseModel):
    """Response after creating a user."""
    id: int
    uuid: str
    username: str
    email: str
    role: str
    group_id: int
    group_name: Optional[str] = None
    full_name: Optional[str]
    is_active: bool


class CreateApiKeyRequest(BaseModel):
    """Request to create an API key for a user."""
    name: str = Field(..., min_length=1, max_length=100)
    expires_at: Optional[datetime] = None


class CreateApiKeyResponse(BaseModel):
    """Response after creating an API key (full_key only available at creation)."""
    id: int
    key_prefix: str
    full_key: str
    name: str


@router.post("/users", response_model=CreateUserResponse)
async def create_user(
    http_request: Request,
    request: CreateUserRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new user with quota defaults from their group."""
    # Validate group exists
    group = await crud.get_group_by_id(db, request.group_id)
    if not group:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Group with id {request.group_id} not found",
        )

    # Check for duplicate username
    existing = await crud.get_user_by_username(db, request.username)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Username '{request.username}' already exists",
        )

    # Check for duplicate email
    existing = await crud.get_user_by_email(db, request.email)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Email '{request.email}' already exists",
        )

    # Hash password and create user
    pw_hash = hash_password(request.password)
    user = await crud.create_user(
        db,
        username=request.username,
        email=request.email,
        password_hash=pw_hash,
        role=request.role,
        full_name=request.full_name,
        group_id=request.group_id,
        college=request.college,
        department=request.department,
        intended_use=request.intended_use,
    )
    # Created in MindRouter by an administrator: a MindRouter account, not one
    # that exists only through an app (bulk-email audiences, migration 088).
    user.last_direct_login_at = datetime.now(timezone.utc)
    # The administrator named the group, which counts if the person later signs in with Entra.
    group_assignment.choose(user, group.id)

    await crud.create_quota(db, user_id=user.id)

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="user.create",
        entity_type="user",
        entity_id=str(user.id),
        after_value={"username": user.username, "email": user.email, "role": user.role.value, "group_id": group.id},
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info(
        "user_created_by_admin",
        admin_id=admin.id,
        user_id=user.id,
        username=user.username,
        group=group.name,
    )

    return CreateUserResponse(
        id=user.id,
        uuid=user.uuid,
        username=user.username,
        email=user.email,
        role=user.role.value,
        group_id=group.id,
        group_name=group.display_name,
        full_name=user.full_name,
        is_active=user.is_active,
    )


@router.post("/users/{user_id}/api-keys", response_model=CreateApiKeyResponse)
async def create_user_api_key(
    user_id: int,
    http_request: Request,
    request: CreateApiKeyRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Create an API key for a user. The full key is only returned once."""
    # Verify user exists
    user = await crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    # Generate key
    full_key, key_hash, key_prefix, key_sha256 = generate_api_key()

    # Create record
    api_key = await crud.create_api_key(
        db,
        user_id=user_id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        name=request.name,
        expires_at=request.expires_at,
        key_sha256=key_sha256,
    )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="apikey.create",
        entity_type="api_key",
        entity_id=str(api_key.id),
        after_value={"key_prefix": key_prefix, "name": request.name, "target_user_id": user_id},
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info(
        "api_key_created_by_admin",
        admin_id=admin.id,
        user_id=user_id,
        api_key_id=api_key.id,
        key_prefix=key_prefix,
    )

    return CreateApiKeyResponse(
        id=api_key.id,
        key_prefix=key_prefix,
        full_key=full_key,
        name=api_key.name,
    )


@router.post("/api-keys/{key_id}/revoke")
async def revoke_api_key_admin(
    key_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Revoke any user's API key (personal or service). Idempotent."""
    api_key = await crud.get_api_key_by_id(db, key_id)
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found",
        )

    already_revoked = api_key.status == ApiKeyStatus.REVOKED
    if not already_revoked:
        await crud.revoke_api_key(db, key_id)
        await crud.log_admin_action(
            db,
            user_id=admin.id,
            action="apikey.revoke",
            entity_type="api_key",
            entity_id=str(key_id),
            before_value={
                "key_prefix": api_key.key_prefix,
                "target_user_id": api_key.user_id,
                "is_service": api_key.is_service,
            },
            ip_address=_get_client_ip(http_request),
        )
        await db.commit()

        logger.info(
            "api_key_revoked_by_admin",
            admin_id=admin.id,
            api_key_id=key_id,
            target_user_id=api_key.user_id,
        )

    return {
        "status": "revoked",
        "api_key_id": key_id,
        "already_revoked": already_revoked,
    }


@router.delete("/api-keys/{key_id}")
async def delete_api_key_admin(
    key_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Hard-delete an API key row.

    Refused (409) when audit rows reference the key — revoke instead;
    deletion is for keys that were never used.
    """
    api_key = await crud.get_api_key_by_id(db, key_id)
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="API key not found",
        )

    references = await crud.count_api_key_references(db, key_id)
    if references:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Key has usage history and cannot be deleted "
                f"(referencing rows: {references}). Revoke it instead."
            ),
        )

    try:
        await crud.delete_api_key(db, key_id)
        await crud.log_admin_action(
            db,
            user_id=admin.id,
            action="apikey.delete",
            entity_type="api_key",
            entity_id=str(key_id),
            before_value={
                "key_prefix": api_key.key_prefix,
                "target_user_id": api_key.user_id,
                "is_service": api_key.is_service,
            },
            ip_address=_get_client_ip(http_request),
        )
        await db.commit()
    except IntegrityError:
        # Race: the key acquired a referencing row between the check
        # above and the delete.  Never echo DB error text.
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Key has usage history and cannot be deleted. Revoke it instead.",
        )

    logger.info(
        "api_key_deleted_by_admin",
        admin_id=admin.id,
        api_key_id=key_id,
        target_user_id=api_key.user_id,
    )

    return {"status": "deleted", "api_key_id": key_id}


class ResetPasswordRequest(BaseModel):
    """Admin request to set a new password on a local account."""
    new_password: str = Field(..., min_length=8, max_length=128)


@router.post("/users/{user_id}/reset-password")
async def reset_user_password(
    user_id: int,
    http_request: Request,
    request: ResetPasswordRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Set a new password for a local user account.

    SSO accounts have no local password and are rejected — they
    authenticate with the identity provider.
    """
    user = await crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    # Gate on the credential, not account_type: a local user in an
    # admin group reports account_type "admin" but still has a password.
    if user.password_hash is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only local accounts have a password; this account uses SSO",
        )

    user.password_hash = hash_password(request.new_password)
    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="user.password_reset",
        entity_type="user",
        entity_id=str(user_id),
        after_value={"username": user.username},
        ip_address=_get_client_ip(http_request),
    )
    await db.commit()

    logger.info(
        "user_password_reset_by_admin",
        admin_id=admin.id,
        target_user_id=user_id,
    )

    return {"status": "password_reset", "user_id": user_id}


@router.delete("/users/{user_id}")
async def delete_user(
    user_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Hard-delete a user and all associated data. Cannot delete yourself."""
    # Prevent self-deletion
    if user_id == admin.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot delete your own account",
        )

    # Verify user exists
    user = await crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    try:
        deleted = await crud.delete_user(db, user_id)
    except IntegrityError:
        # A table referencing users.id was missed by the cascade (new
        # feature table?) — surface a clean conflict, not a 500.  Never
        # echo the DB error text: DBAPIError messages embed statement
        # parameters.
        await db.rollback()
        logger.exception("user_delete_integrity_error", target_user_id=user_id)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "User still has dependent records that could not be removed; "
                "see server logs. Deactivate the account instead."
            ),
        )
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete user",
        )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="user.delete",
        entity_type="user",
        entity_id=str(user_id),
        before_value={"username": user.username, "email": user.email},
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info(
        "user_deleted_by_admin",
        admin_id=admin.id,
        deleted_user_id=user_id,
        deleted_username=user.username,
    )

    return {"status": "deleted", "user_id": user_id}


# User Detail
@router.get("/users/{user_id}")
async def get_user_detail(
    user_id: int,
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """Get full user profile with usage stats, API keys, and monthly usage."""
    stats = await crud.get_user_with_stats(db, user_id)
    if not stats:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    user = stats["user"]
    monthly_usage = await crud.get_user_monthly_usage(db, user_id)

    # Per-key token totals
    api_key_ids = [k.id for k in stats["api_keys"]]
    key_token_totals = await crud.get_api_key_token_totals(db, api_key_ids)
    rpm_limit, rpm_source = aggregate_rpm(user, stats["quota"], await load_rpm_settings(db))

    return {
        "user": {
            "id": user.id,
            "uuid": user.uuid,
            "username": user.username,
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role.value,
            "group_id": user.group_id,
            "group_name": user.group.display_name if user.group else None,
            **_group_origin(user),
            "entra_rules_fitting": user.directory_matches,
            "entra_checked_at": user.directory_checked_at.isoformat() if user.directory_checked_at else None,
            "college": user.college,
            "department": user.department,
            "intended_use": user.intended_use,
            "is_active": user.is_active,
            "created_at": user.created_at.isoformat(),
            "last_login_at": user.last_login_at.isoformat() if user.last_login_at else None,
        },
        "stats": {
            "total_tokens": stats["total_tokens"],
            "prompt_tokens": stats["prompt_tokens"],
            "completion_tokens": stats["completion_tokens"],
            "request_count": stats["request_count"],
            "favorite_models": [{"model": m, "count": c} for m, c in stats["favorite_models"]],
            "api_key_count": stats["api_key_count"],
        },
        "quota": {
            "token_budget": effective_token_budget(stats["user"], stats["quota"]),
            "tokens_used": stats["quota"].tokens_used,
            "lifetime_tokens_used": stats["quota"].lifetime_tokens_used,
            "rpm_limit": rpm_limit,
            "rpm_limit_source": rpm_source,
            "weight_override": stats["quota"].weight_override,
        } if stats["quota"] else None,
        "api_keys": [
            {
                "id": k.id,
                "key_prefix": k.key_prefix,
                "name": k.name,
                "status": k.status.value,
                "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
                "usage_count": k.usage_count,
                "created_at": k.created_at.isoformat(),
                "token_totals": key_token_totals.get(k.id, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}),
            }
            for k in stats["api_keys"]
        ],
        "monthly_usage": monthly_usage,
    }


class UpdateUserRequest(BaseModel):
    """Request to update a user's profile."""
    group_id: Optional[int] = Field(
        None, description="Choose the group. The choice wins over Entra rules, unless only Entra decides (then 409)"
    )
    pinned_group_id: Optional[int] = Field(
        None, description="Only null: forget the chosen group, so that the rules decide at the next sign-in"
    )
    group_set_at: Optional[datetime] = Field(
        None, description="As read. With a group_id, 409 when the group was decided anew since then"
    )
    full_name: Optional[str] = None
    college: Optional[str] = None
    department: Optional[str] = None
    intended_use: Optional[str] = None
    is_active: Optional[bool] = None


@router.patch("/users/{user_id}")
async def update_user(
    user_id: int,
    http_request: Request,
    request: UpdateUserRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Update user profile, group, or status."""
    user = await crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )

    updates = request.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fields to update",
        )
    await group_assignment.lock(db, user)

    # null counts too: nobody has a time yet right after the upgrade.
    as_read = "group_set_at" in updates
    read_at = updates.pop("group_set_at", None)
    if (
        as_read and updates.get("group_id") is not None
        and (
            updates["group_id"] != user.group_id
            or updates.get("pinned_group_id", user.pinned_group_id) != user.pinned_group_id
        )
        and group_assignment.changed_since(user, read_at)
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This person's group changed since you read it. Read the person again, or leave out group_set_at.",
        )

    # Somebody who reads a person, changes a name and sends everything back
    # chooses nothing. group_id alone is a choice, also of the present group.
    sent_back = False
    if updates.get("group_id") is not None and "pinned_group_id" in updates:
        if updates["pinned_group_id"] == user.pinned_group_id:
            del updates["pinned_group_id"]
            sent_back = updates["group_id"] == user.group_id

    # Validate group if changing
    if "group_id" in updates and updates["group_id"] is not None and not sent_back:
        group = await crud.get_group_by_id(db, updates["group_id"])
        if not group:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Group with id {updates['group_id']} not found",
            )

        problem = group_assignment.manual_choice_problem(await group_assignment.load(db), user, group)
        if problem:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=problem)

    # null gives the decision back; choosing a group is what group_id is for.
    release = "pinned_group_id" in updates
    if release and (updates["pinned_group_id"] is not None or updates.get("group_id") is not None):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="pinned_group_id can only be set to null. Send group_id to choose a group for this person.",
        )

    before_value = (
        {"group_id": user.group_id, "pinned_group_id": user.pinned_group_id}
        if release or "group_id" in updates else None
    )
    if release:
        try:
            await group_assignment.release(db, user)
        except AssignmentError as e:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await crud.update_user(
        db, user_id, pin_group=not sent_back, **{k: v for k, v in updates.items() if k != "pinned_group_id"}
    )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="user.update",
        entity_type="user",
        entity_id=str(user_id),
        before_value=before_value,
        after_value=updates,
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    return {"status": "updated", "user_id": user_id}


# Group Management
class CreateGroupRequest(BaseModel):
    """Request to create a group."""
    name: str = Field(..., min_length=1, max_length=50)
    display_name: str = Field(..., min_length=1, max_length=100)
    description: Optional[str] = None
    token_budget: int = Field(default=100000, ge=0)
    rpm_limit: Optional[int] = Field(
        None, ge=0, le=MAX_RPM,
        description=(
            "Aggregate RPM limit: requests per minute for each member, to all models together. "
            "null = the MindRouter-wide default, 0 = no limit."
        ),
    )
    scheduler_weight: int = Field(default=1, ge=1)
    is_admin: bool = False
    is_auditor: bool = False


class UpdateGroupRequest(BaseModel):
    """Request to update a group."""
    display_name: Optional[str] = None
    description: Optional[str] = None
    token_budget: Optional[int] = Field(None, ge=0)
    rpm_limit: Optional[int] = Field(
        None, ge=0, le=MAX_RPM,
        description=(
            "Aggregate RPM limit: requests per minute for each member, to all models together. Leave out to keep it; "
            "null = the MindRouter-wide default, 0 = no limit."
        ),
    )
    scheduler_weight: Optional[int] = Field(None, ge=1)
    is_admin: Optional[bool] = None
    is_auditor: Optional[bool] = None


@router.get("/groups")
async def list_groups(
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List all groups with user counts."""
    groups_with_counts = await crud.get_all_groups_with_counts(db)
    assignment = await group_assignment.load(db)
    return {
        # What a group whose rpm_limit is null gets.
        "default_rpm_limit": (await load_rpm_settings(db)).default,
        "groups": [
            {
                "id": g.id,
                "name": g.name,
                "display_name": g.display_name,
                "description": g.description,
                "token_budget": g.token_budget,
                "rpm_limit": g.rpm_limit,
                "scheduler_weight": g.scheduler_weight,
                "is_admin": g.is_admin,
                "is_auditor": g.is_auditor,
                "user_count": count,
                "entra_rule_count": len(assignment.rules_for(g.name)),
            }
            for g, count in groups_with_counts
        ],
    }


# Who decides a person's group: MindRouter, Entra rules, or both
class GroupRuleBody(BaseModel):
    """One rule: people in this Entra group, or with this app role, get that MindRouter group."""
    kind: str = Field(..., description="'group' (an Entra group) or 'role' (an app role of MindRouter's app registration)")
    value: str = Field(..., description="The Entra group's object ID, or the app role's value")
    group: str = Field(..., description="Slug of the MindRouter group; not an administrator or auditor group")
    label: Optional[str] = Field(None, description="A note for administrators, such as the Entra group's name")


class GroupAssignmentBody(BaseModel):
    """What is left out stays as it is. `rules` replaces the whole list, in order: the first rule that fits decides."""
    decided_by: Optional[str] = Field(None, description="'mindrouter', 'both' or 'entra'")
    trial: Optional[bool] = Field(None, description="While MindRouter decides: ask Entra at each sign-in, but move nobody")
    rules: Optional[List[GroupRuleBody]] = None
    revision: Optional[int] = Field(None, description="As last read. Refused with 409 if somebody saved a change since")


async def _group_assignment_answer(db: AsyncSession, assignment) -> dict:
    people = await group_assignment.people_per_rule(db)
    return {
        **assignment.as_dict(),
        "rules": [{**r.as_dict(), "people": people.get(r.key, 0)} for r in assignment.rules],
        "entra_available": group_assignment.current_entra_problem() is None,
        "entra_problem": group_assignment.current_entra_problem(),
        "last_lookup_failure": await group_assignment.lookup_status(db) if assignment.asks_entra else None,
    }


@router.get("/group-assignment")
async def get_group_assignment(
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """Who decides a person's group, and the rules. `people` counts who fitted a rule when Entra was last asked."""
    return await _group_assignment_answer(db, await group_assignment.load(db))


@router.put("/group-assignment")
async def put_group_assignment(
    http_request: Request,
    request: GroupAssignmentBody,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Change who decides, the rules, or both. Nobody moves before their next sign-in."""
    new = {k: v for k, v in request.model_dump(exclude_unset=True).items() if v is not None}
    if not new.keys() - {"revision"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No fields to update")
    try:
        assignment = await group_assignment.save(db, new, actor_id=admin.id, ip_address=_get_client_ip(http_request))
        await db.commit()
    except StaleRevision as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    except AssignmentError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    return await _group_assignment_answer(db, assignment)


@router.get("/group-assignment/preview")
async def preview_group_assignment(
    decided_by: Optional[str] = Query(None, description="Also list who would move under this choice"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """What each choice would do with the present rules, from what Entra answered at each person's last sign-in."""
    if decided_by is not None and decided_by not in MODES:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="decided_by must be 'mindrouter', 'both' or 'entra'")
    rows = await group_assignment.preview(db, await group_assignment.load(db))
    answer: dict = {"choices": {mode: group_assignment.preview_counts(r) for mode, r in rows.items()}}
    if decided_by is not None:
        moving = [r for r in rows[decided_by] if r.moves]
        answer["moves"] = {
            "decided_by": decided_by, "total": len(moving), "skip": skip, "limit": limit,
            "users": [
                {"id": r.user.id, "username": r.user.username, "group_now": r.now.name if r.now else None,
                 # By the job title, which MindRouter does not store.
                 "group_then": None if r.reason == "own_rule" else r.then.name, "reason": r.reason}
                for r in moving[skip:skip + limit]
            ],
        }
    return answer


@router.post("/groups")
async def create_group(
    http_request: Request,
    request: CreateGroupRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Create a new group."""
    existing = await crud.get_group_by_name(db, request.name)
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Group with name '{request.name}' already exists",
        )

    group = await crud.create_group(
        db,
        name=request.name,
        display_name=request.display_name,
        description=request.description,
        token_budget=request.token_budget,
        rpm_limit=request.rpm_limit,
        scheduler_weight=request.scheduler_weight,
        is_admin=request.is_admin,
        is_auditor=request.is_auditor,
    )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="group.create",
        entity_type="group",
        entity_id=str(group.id),
        after_value={"name": group.name, "display_name": group.display_name, "token_budget": request.token_budget, "rpm_limit": request.rpm_limit, "is_auditor": group.is_auditor},
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info("group_created", admin_id=admin.id, group_id=group.id, name=group.name)

    return {
        "id": group.id,
        "name": group.name,
        "display_name": group.display_name,
    }


@router.patch("/groups/{group_id}")
async def update_group(
    group_id: int,
    http_request: Request,
    request: UpdateGroupRequest,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Update group defaults."""
    updates = request.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No fields to update",
        )

    previous = await crud.get_group_by_id(db, group_id)
    before = {name: getattr(previous, name) for name in updates} if previous else None
    try:
        group = await crud.update_group(db, group_id, **updates)
    except AssignmentError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    if not group:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Group not found",
        )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="group.update",
        entity_type="group",
        entity_id=str(group_id),
        before_value=before,
        after_value=updates,
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info("group_updated", admin_id=admin.id, group_id=group_id, fields=list(updates.keys()))

    return {"status": "updated", "group_id": group_id}


@router.delete("/groups/{group_id}")
async def delete_group(
    group_id: int,
    http_request: Request,
    admin: User = Depends(require_admin()),
    db: AsyncSession = Depends(get_async_db),
):
    """Delete a group (fails if users are assigned or Entra rules point to it)."""
    try:
        deleted = await crud.delete_group(db, group_id)
    except AssignmentError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete group with active users. Reassign users first.",
        )

    await crud.log_admin_action(
        db,
        user_id=admin.id,
        action="group.delete",
        entity_type="group",
        entity_id=str(group_id),
        ip_address=_get_client_ip(http_request),
    )

    await db.commit()

    logger.info("group_deleted", admin_id=admin.id, group_id=group_id)

    return {"status": "deleted", "group_id": group_id}


# API Keys listing
@router.get("/api-keys")
async def list_api_keys(
    search: Optional[str] = Query(None),
    key_status: Optional[str] = Query(None, alias="status"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    admin: User = Depends(require_admin_read()),
    db: AsyncSession = Depends(get_async_db),
):
    """List all API keys with user info."""
    keys, total = await crud.get_all_api_keys(
        db, skip=skip, limit=limit, search=search, status_filter=key_status
    )

    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "api_keys": [
            {
                "id": k.id,
                "key_prefix": k.key_prefix,
                "name": k.name,
                "status": k.status.value,
                "user_id": k.user_id,
                "username": k.user.username if k.user else None,
                "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
                "usage_count": k.usage_count,
                "created_at": k.created_at.isoformat(),
            }
            for k in keys
        ],
    }


# ── Top Active Users ────────────────────────────────────────

WINDOW_CHOICES = {
    "1m": 60,
    "1h": 3600,
    "4h": 14400,
    "12h": 43200,
    "24h": 86400,
}


@router.get("/top-users")
async def get_top_active_users(
    window: str = Query("1h", description="Time window: 1m, 1h, 4h, 12h, 24h"),
    admin: User = Depends(require_admin_read_or_session()),
    db: AsyncSession = Depends(get_async_db),
):
    """Return top 10 most active users by token usage within a time window."""
    window_seconds = WINDOW_CHOICES.get(window)
    if window_seconds is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid window. Choose from: {', '.join(WINDOW_CHOICES)}",
        )

    rows = await crud.get_top_active_users(db, window_seconds=window_seconds, limit=10)
    return {"window": window, "window_seconds": window_seconds, "users": rows}
