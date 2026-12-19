############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# device_linking.py: Device linking API endpoints
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Device linking API endpoints for CLI/desktop client pairing.

The client requests a link, the user approves it in the browser, and the client
claims an API key. Two secrets keep those roles apart:

* ``approval_token`` is in the URL the user opens, so it can end up in browser
  history or a chat message. It can review and poll a request, nothing more.
* ``device_code`` goes only to the client that made the request, and is needed
  to claim the key. It is derived from SECRET_KEY rather than stored.

The key is created when it is claimed, so its plaintext is never stored and
works the same with any number of workers.
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.client_ip import get_client_ip
from backend.app.core.redis_client import check_rpm
from backend.app.db import crud
from backend.app.db.models import DeviceLinkRequestStatus
from backend.app.db.session import get_async_db
from backend.app.logging_config import get_logger
from backend.app.security import generate_api_key
from backend.app.settings import get_settings

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/device-link", tags=["device-linking"])

# How long the user has to review a request.
DEVICE_LINK_TTL_SECONDS = 3600
# How long the client has to claim its key once approved.
DEVICE_LINK_CLAIM_SECONDS = 900
# New link requests per minute from one address. The endpoint is
# unauthenticated and every call writes a row.
DEVICE_LINK_REQUESTS_PER_MINUTE = 10


class DeviceLinkRequestCreate(BaseModel):
    """Request to create a device link."""
    device_name: str = Field(..., min_length=1, max_length=200)
    platform: str = Field(..., min_length=1, max_length=50)
    client_version: Optional[str] = Field(None, max_length=50)
    app_slug: Optional[str] = Field(None, max_length=64)


class DeviceLinkRequestResponse(BaseModel):
    """Response after creating a device link request."""
    request_id: int
    approval_token: str
    approval_url: str
    device_code: str
    expires_at: datetime


class DeviceLinkStatusResponse(BaseModel):
    """Response for polling device link status."""
    status: str
    error: Optional[str] = None


class DeviceLinkClaim(BaseModel):
    """The client's proof that it made the request."""
    device_code: str = Field(..., min_length=1, max_length=128)


class DeviceLinkClaimResponse(BaseModel):
    """The issued API key. Returned once."""
    api_key: str
    expires_at: datetime


def device_code_for(approval_token: str) -> str:
    """The claim secret for a request."""
    return hmac.new(
        get_settings().secret_key.encode(),
        b"device-link-claim:" + approval_token.encode(),
        hashlib.sha256,
    ).hexdigest()


def is_past(moment: datetime) -> bool:
    """Whether a stored time has passed (MariaDB returns it without a zone)."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment < datetime.now(timezone.utc)


@router.post("/request", response_model=DeviceLinkRequestResponse)
async def create_device_link_request(
    body: DeviceLinkRequestCreate,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Create a device link request.

    The client opens ``approval_url`` in a browser, polls the status, and
    claims its key with ``device_code`` once the user has approved.
    """
    ip_address = get_client_ip(request)
    allowed, _ = await check_rpm(
        f"device-link:{ip_address}", DEVICE_LINK_REQUESTS_PER_MINUTE
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many device link requests. Try again in a minute.",
            headers={"Retry-After": "60"},
        )

    if not await crud.device_app_allowed(db, body.app_slug):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"App '{body.app_slug}' is not allowed to request device links"
                if body.app_slug
                else "An app_slug is required to request a device link"
            ),
        )

    approval_token = secrets.token_urlsafe(48)
    req = await crud.create_device_link_request(
        db=db,
        device_name=body.device_name,
        platform=body.platform,
        approval_token=approval_token,
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=DEVICE_LINK_TTL_SECONDS),
        client_version=body.client_version,
        ip_address=ip_address,
        user_agent=request.headers.get("user-agent", "")[:500],
    )
    await db.commit()

    logger.info(
        "device_link_request_created",
        request_id=req.id,
        device_name=body.device_name,
        platform=body.platform,
        app_slug=body.app_slug,
    )

    return DeviceLinkRequestResponse(
        request_id=req.id,
        approval_token=approval_token,
        approval_url=f"{get_settings().app_base_url}/dashboard/device-link/{approval_token}",
        device_code=device_code_for(approval_token),
        expires_at=req.expires_at,
    )


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Device link request not found",
    )


@router.get("/{approval_token}/status", response_model=DeviceLinkStatusResponse)
async def get_device_link_status(
    approval_token: str,
    db: AsyncSession = Depends(get_async_db),
):
    """Poll a request: pending, approved, denied or expired. Once it is
    approved, claim the key with POST /{approval_token}/claim."""
    req = await crud.get_device_link_request_by_token(db, approval_token)
    if not req:
        raise _not_found()

    if req.status == DeviceLinkRequestStatus.PENDING and is_past(req.expires_at):
        await crud.expire_device_link_request(db, req.id)
        await db.commit()
        return DeviceLinkStatusResponse(
            status="expired", error="Device link request has expired"
        )
    if (
        req.status == DeviceLinkRequestStatus.APPROVED
        and req.api_key_id is None
        and is_past(req.expires_at)
    ):
        return DeviceLinkStatusResponse(
            status="expired", error="The approval was not claimed in time"
        )
    return DeviceLinkStatusResponse(status=req.status.value)


@router.post("/{approval_token}/claim", response_model=DeviceLinkClaimResponse)
async def claim_device_link_key(
    approval_token: str,
    body: DeviceLinkClaim,
    request: Request,
    db: AsyncSession = Depends(get_async_db),
):
    """Exchange an approved request for its API key, once."""
    # Same answer for a wrong code and an unknown request.
    if not hmac.compare_digest(
        device_code_for(approval_token).encode(), body.device_code.encode()
    ):
        raise _not_found()
    req = await crud.get_device_link_request_by_token(db, approval_token, for_update=True)
    if not req:
        raise _not_found()

    if req.status != DeviceLinkRequestStatus.APPROVED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Device link request is {req.status.value}",
        )
    if req.api_key_id is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The API key for this request was already claimed",
        )
    if is_past(req.expires_at):
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="The approval was not claimed in time",
        )

    user = await crud.get_user_by_id(db, req.user_id) if req.user_id else None
    if not user or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Account is inactive"
        )
    max_keys = user.group.max_api_keys if user.group else 16
    if await crud.count_user_active_api_keys(db, user.id) >= max_keys:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="The account has reached its maximum number of API keys",
        )

    expiry_days = user.group.api_key_expiry_days if user.group else 45
    expires_at = datetime.now(timezone.utc) + timedelta(days=expiry_days)
    full_key, key_hash, key_prefix, key_sha256 = generate_api_key()
    api_key = await crud.create_api_key(
        db=db,
        user_id=user.id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        name=f"Device: {req.device_name}"[:100],
        expires_at=expires_at,
        key_sha256=key_sha256,
    )
    req.api_key_id = api_key.id
    await crud.log_admin_action(
        db, user_id=user.id, action="apikey.create",
        entity_type="api_key", entity_id=str(api_key.id),
        ip_address=get_client_ip(request),
        detail=f"device_link name={req.device_name} prefix={key_prefix}",
    )
    await db.commit()
    return DeviceLinkClaimResponse(api_key=full_key, expires_at=expires_at)
