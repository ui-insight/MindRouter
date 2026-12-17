############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# crud.py: Database CRUD operations for all entities
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Database CRUD operations for MindRouter."""

import decimal
import json as _json
import re
from datetime import datetime, timedelta, timezone
from enum import Enum as PyEnum
import time as _time
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy import DateTime as SADateTime, and_, case, delete, exists, func, or_, select, update, cast, String
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models import (
    MODELLESS_ENGINES,
    AdminAuditLog,
    AllowedDeviceApp,
    ApiKey,
    App,
    ApiKeyStatus,
    AppConfig,
    Artifact,
    Backend,
    BackendEngine,
    BackendStatus,
    BackendTelemetry,
    BlogPost,
    DeviceLinkRequest,
    DeviceLinkRequestStatus,
    DlpAlert,
    DlpSeverity,
    EmailLog,
    GPUDevice,
    GPUDeviceTelemetry,
    Group,
    MeshJob,
    MeshJobStatus,
    Model,
    ModelAlias,
    ModelArchivedStats,
    ModelDescriptionCache,
    Modality,
    Node,
    NodeStatus,
    NodeTelemetry,
    Quota,
    QuotaRequest,
    QuotaRequestStatus,
    Conversation,
    ConversationItem,
    RegistryMeta,
    Request,
    RequestStatus,
    Response,
    SchedulerDecision,
    ServiceKeyRequest,
    ServiceKeyRequestStatus,
    PaidKeyRequest,
    PaidKeyRequestStatus,
    PaidUsage,
    StoredResponse,
    StoredResponseStatus,
    User,
    UserImage,
    UserRole,
    VideoAsset,
    VideoAssetKind,
    VideoJob,
    VideoJobStatus,
    VideoProject,
    VideoShot,
    WebSearchLog,
    VideoShotStatus,
    VideoShotType,
    VideoTransition,
)
from backend.app.logging_config import get_logger
from backend.app.security.scopes import APP_CREDENTIAL_SCOPES, format_scopes
from backend.app.core.quota_budget import effective_token_budget

logger = get_logger(__name__)


def _ensure_aware(dt: Optional[datetime]) -> Optional[datetime]:
    """Ensure a datetime is timezone-aware (MariaDB returns naive datetimes)."""
    if dt is not None and dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


# Group CRUD
async def create_group(
    db: AsyncSession,
    name: str,
    display_name: str,
    description: Optional[str] = None,
    token_budget: int = 100000,
    rpm_limit: int = 30,
    scheduler_weight: int = 1,
    is_admin: bool = False,
    is_auditor: bool = False,
    api_key_expiry_days: int = 45,
    max_api_keys: int = 16,
) -> Group:
    """Create a new group."""
    group = Group(
        name=name,
        display_name=display_name,
        description=description,
        token_budget=token_budget,
        rpm_limit=rpm_limit,
        scheduler_weight=scheduler_weight,
        is_admin=is_admin,
        is_auditor=is_auditor,
        api_key_expiry_days=api_key_expiry_days,
        max_api_keys=max_api_keys,
    )
    db.add(group)
    await db.flush()
    return group


async def get_group_by_id(db: AsyncSession, group_id: int) -> Optional[Group]:
    """Get group by ID."""
    result = await db.execute(select(Group).where(Group.id == group_id))
    return result.scalar_one_or_none()


async def get_group_by_name(db: AsyncSession, name: str) -> Optional[Group]:
    """Get group by name."""
    result = await db.execute(select(Group).where(Group.name == name))
    return result.scalar_one_or_none()


async def get_all_groups(db: AsyncSession) -> List[Group]:
    """Get all groups."""
    result = await db.execute(select(Group).order_by(Group.name))
    return list(result.scalars().all())


async def get_all_groups_with_counts(db: AsyncSession) -> List[Tuple[Group, int]]:
    """Get all groups with user counts."""
    result = await db.execute(
        select(Group, func.count(User.id).label("user_count"))
        .outerjoin(User, and_(User.group_id == Group.id, User.deleted_at.is_(None)))
        .group_by(Group.id)
        .order_by(Group.name)
    )
    return [(row[0], row[1]) for row in result.all()]


async def update_group(db: AsyncSession, group_id: int, **kwargs) -> Optional[Group]:
    """Update a group's fields."""
    result = await db.execute(select(Group).where(Group.id == group_id))
    group = result.scalar_one_or_none()
    if not group:
        return None
    for key, value in kwargs.items():
        if hasattr(group, key):
            setattr(group, key, value)
    await db.flush()

    # Propagate quota-related fields to existing user quotas
    quota_fields = {}
    if "rpm_limit" in kwargs:
        quota_fields["rpm_limit"] = kwargs["rpm_limit"]
    if quota_fields:
        user_ids = select(User.id).where(User.group_id == group_id)
        await db.execute(
            update(Quota).where(Quota.user_id.in_(user_ids)).values(**quota_fields)
        )
        await db.flush()

    return group


async def delete_group(db: AsyncSession, group_id: int) -> bool:
    """Delete a group. Fails if users are assigned to it."""
    # Check for users in this group
    result = await db.execute(
        select(User).where(and_(User.group_id == group_id, User.deleted_at.is_(None))).limit(1)
    )
    if result.scalar_one_or_none():
        return False

    result = await db.execute(select(Group).where(Group.id == group_id))
    group = result.scalar_one_or_none()
    if group:
        await db.delete(group)
        await db.flush()
        return True
    return False


# User CRUD
async def get_user_by_id(db: AsyncSession, user_id: int) -> Optional[User]:
    """Get user by ID with group eagerly loaded."""
    result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.id == user_id)
    )
    return result.scalar_one_or_none()


async def get_user_by_username(db: AsyncSession, username: str) -> Optional[User]:
    """Get user by username with group eagerly loaded."""
    result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.username == username)
    )
    return result.scalar_one_or_none()


async def get_user_by_email(db: AsyncSession, email: str) -> Optional[User]:
    """Get user by email with group eagerly loaded."""
    result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.email == email)
    )
    return result.scalar_one_or_none()


async def get_user_by_azure_oid(db: AsyncSession, azure_oid: str) -> Optional[User]:
    """Get user by Azure AD object ID with group eagerly loaded."""
    result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.azure_oid == azure_oid)
    )
    return result.scalar_one_or_none()


async def get_user_by_sso_subject(db: AsyncSession, provider: str, subject: str) -> Optional[User]:
    """Get user by generic SSO identity (provider, subject) with group eagerly loaded."""
    result = await db.execute(
        select(User)
        .options(selectinload(User.group))
        .where(User.sso_provider == provider, User.sso_subject == subject)
    )
    return result.scalar_one_or_none()


async def create_user(
    db: AsyncSession,
    username: str,
    email: str,
    password_hash: Optional[str] = None,
    role: UserRole = UserRole.STUDENT,
    full_name: Optional[str] = None,
    group_id: Optional[int] = None,
    college: Optional[str] = None,
    department: Optional[str] = None,
    intended_use: Optional[str] = None,
) -> User:
    """Create a new user."""
    user = User(
        username=username,
        email=email,
        password_hash=password_hash,
        role=role,
        full_name=full_name,
        group_id=group_id,
        college=college,
        department=department,
        intended_use=intended_use,
    )
    db.add(user)
    await db.flush()
    return user


async def get_active_user_count(db: AsyncSession, since_hours: int = 24) -> int:
    """Count distinct users who made requests in the last N hours."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)
    result = await db.execute(
        select(func.count(func.distinct(Request.user_id)))
        .where(Request.created_at >= cutoff)
    )
    return result.scalar_one() or 0


async def get_users(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 100,
    role: Optional[UserRole] = None,
    group_id: Optional[int] = None,
    is_active: Optional[bool] = None,
    search: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_dir: str = "desc",
    account_type: Optional[str] = None,
    image_override: Optional[str] = None,
) -> Tuple[List[User], int]:
    """Get list of users with optional filtering and sorting. Returns (users, total_count).

    account_type filters by badge classification ("admin" | "sso" | "local"),
    mutually exclusive with precedence admin > sso > local.

    image_override selects on the TRI-STATE image flag, which cannot be
    expressed with a plain boolean filter because NULL means "inherit the
    global default":
        "on"     explicitly forced ON
        "off"    explicitly forced OFF
        "set"    has any explicit override
        "unset"  inherits the global default
    """
    conditions = [User.deleted_at.is_(None)]
    if role:
        conditions.append(User.role == role)
    if group_id is not None:
        conditions.append(User.group_id == group_id)
    if is_active is not None:
        conditions.append(User.is_active == is_active)
    if account_type in ("admin", "sso", "local"):
        admin_group_ids = select(Group.id).where(Group.is_admin.is_(True))
        if account_type == "admin":
            conditions.append(User.group_id.in_(admin_group_ids))
        else:
            # Non-admin accounts: users with no group or a non-admin group
            conditions.append(
                or_(User.group_id.is_(None), User.group_id.not_in(admin_group_ids))
            )
            if account_type == "sso":
                conditions.append(User.azure_oid.isnot(None))
            else:
                conditions.append(User.azure_oid.is_(None))
    if image_override in ("on", "off", "set", "unset"):
        col = User.image_generation_enabled
        conditions.append({
            "on": col.is_(True),
            "off": col.is_(False),
            "set": col.isnot(None),
            "unset": col.is_(None),
        }[image_override])
    if search:
        search_pattern = f"%{search}%"
        conditions.append(
            or_(
                User.username.ilike(search_pattern),
                User.email.ilike(search_pattern),
                User.full_name.ilike(search_pattern),
            )
        )

    where_clause = and_(*conditions)

    # Total count
    count_result = await db.execute(select(func.count(User.id)).where(where_clause))
    total = count_result.scalar_one()

    # Determine sort order
    asc = sort_dir.lower() == "asc"

    if sort_by == "tokens":
        # Sort by total tokens (live + archived) via subqueries
        token_subq = (
            select(
                Request.user_id,
                func.coalesce(func.sum(Request.total_tokens), 0).label("total_tokens"),
            )
            .where(Request.total_tokens.isnot(None))
            .group_by(Request.user_id)
            .subquery()
        )
        query = (
            select(User)
            .options(selectinload(User.group))
            .outerjoin(token_subq, User.id == token_subq.c.user_id)
            .outerjoin(Quota, User.id == Quota.user_id)
            .where(where_clause)
        )
        order_col = (
            func.coalesce(token_subq.c.total_tokens, 0)
            + func.coalesce(Quota.archived_total_tokens, 0)
        )
        query = query.order_by(order_col.asc() if asc else order_col.desc())
    elif sort_by == "last_login":
        query = (
            select(User)
            .options(selectinload(User.group))
            .where(where_clause)
        )
        # NULLS LAST for asc, NULLS FIRST for desc (so never-logged-in users go to end)
        if asc:
            query = query.order_by(
                case((User.last_login_at.is_(None), 1), else_=0),
                User.last_login_at.asc(),
            )
        else:
            query = query.order_by(
                case((User.last_login_at.is_(None), 1), else_=0),
                User.last_login_at.desc(),
            )
    elif sort_by == "name":
        query = (
            select(User)
            .options(selectinload(User.group))
            .where(where_clause)
            .order_by(User.username.asc() if asc else User.username.desc())
        )
    else:
        # Default: sort by created_at
        query = (
            select(User)
            .options(selectinload(User.group))
            .where(where_clause)
            .order_by(User.created_at.asc() if asc else User.created_at.desc())
        )

    query = query.offset(skip).limit(limit)
    result = await db.execute(query)
    return list(result.scalars().all()), total


async def get_user_token_totals(db: AsyncSession, user_ids: List[int]) -> dict:
    """Get token totals for a list of user IDs.

    Includes archived offsets from the quotas table so totals stay
    correct after retention deletes old requests.

    Returns {user_id: {prompt_tokens, completion_tokens, total_tokens}}.
    """
    if not user_ids:
        return {}

    # Live totals from requests table
    result = await db.execute(
        select(
            Request.user_id,
            func.coalesce(func.sum(Request.prompt_tokens), 0),
            func.coalesce(func.sum(Request.completion_tokens), 0),
            func.coalesce(func.sum(Request.total_tokens), 0),
        )
        .where(Request.user_id.in_(user_ids), Request.total_tokens.isnot(None))
        .group_by(Request.user_id)
    )
    totals = {
        row[0]: {
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "total_tokens": int(row[3]),
        }
        for row in result.all()
    }

    # Add archived offsets
    arch_result = await db.execute(
        select(
            Quota.user_id,
            Quota.archived_prompt_tokens,
            Quota.archived_completion_tokens,
            Quota.archived_total_tokens,
        ).where(Quota.user_id.in_(user_ids))
    )
    for uid, a_prompt, a_comp, a_total in arch_result.all():
        if uid in totals:
            totals[uid]["prompt_tokens"] += int(a_prompt)
            totals[uid]["completion_tokens"] += int(a_comp)
            totals[uid]["total_tokens"] += int(a_total)
        elif a_total > 0:
            totals[uid] = {
                "prompt_tokens": int(a_prompt),
                "completion_tokens": int(a_comp),
                "total_tokens": int(a_total),
            }

    return totals


async def get_api_key_token_totals(
    db: AsyncSession, api_key_ids: List[int]
) -> dict:
    """Get token totals for a list of API key IDs.

    Merges live sums from ``requests`` with archived offsets stored on
    ``api_keys`` so that lifetime counters stay correct after retention
    deletes old rows.

    Returns {api_key_id: {prompt_tokens, completion_tokens, total_tokens}}.
    """
    if not api_key_ids:
        return {}

    # Live totals from requests table
    live_result = await db.execute(
        select(
            Request.api_key_id,
            func.coalesce(func.sum(Request.prompt_tokens), 0),
            func.coalesce(func.sum(Request.completion_tokens), 0),
            func.coalesce(func.sum(Request.total_tokens), 0),
        )
        .where(Request.api_key_id.in_(api_key_ids), Request.total_tokens.isnot(None))
        .group_by(Request.api_key_id)
    )
    live_map = {row[0]: (int(row[1]), int(row[2]), int(row[3])) for row in live_result.all()}

    # Archived offsets from api_keys
    arch_result = await db.execute(
        select(
            ApiKey.id,
            ApiKey.archived_prompt_tokens,
            ApiKey.archived_completion_tokens,
            ApiKey.archived_total_tokens,
        ).where(ApiKey.id.in_(api_key_ids))
    )

    merged: dict = {}
    for kid, a_p, a_c, a_t in arch_result.all():
        l_p, l_c, l_t = live_map.get(kid, (0, 0, 0))
        merged[kid] = {
            "prompt_tokens": l_p + int(a_p),
            "completion_tokens": l_c + int(a_c),
            "total_tokens": l_t + int(a_t),
        }
    return merged


async def get_model_token_totals(
    db: AsyncSession, limit: int = 20
) -> List[dict]:
    """Get token totals grouped by model, ordered by total descending.

    Includes archived offsets from model_archived_stats so totals stay
    correct after retention deletes old requests.

    Returns [{model, prompt_tokens, completion_tokens, total_tokens, request_count}].
    """
    # Live totals from requests table
    result = await db.execute(
        select(
            Request.model,
            func.coalesce(func.sum(Request.prompt_tokens), 0),
            func.coalesce(func.sum(Request.completion_tokens), 0),
            func.coalesce(func.sum(Request.total_tokens), 0),
            func.count(Request.id),
        )
        .where(Request.total_tokens.isnot(None))
        .group_by(Request.model)
    )
    by_model: dict[str, dict] = {}
    for row in result.all():
        by_model[row[0]] = {
            "model": row[0],
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "total_tokens": int(row[3]),
            "request_count": int(row[4]),
        }

    # Merge archived offsets
    arch_result = await db.execute(select(ModelArchivedStats))
    for arch in arch_result.scalars().all():
        if arch.model in by_model:
            by_model[arch.model]["prompt_tokens"] += arch.archived_prompt_tokens
            by_model[arch.model]["completion_tokens"] += arch.archived_completion_tokens
            by_model[arch.model]["total_tokens"] += arch.archived_total_tokens
            by_model[arch.model]["request_count"] += arch.archived_request_count
        elif arch.archived_total_tokens > 0:
            by_model[arch.model] = {
                "model": arch.model,
                "prompt_tokens": arch.archived_prompt_tokens,
                "completion_tokens": arch.archived_completion_tokens,
                "total_tokens": arch.archived_total_tokens,
                "request_count": arch.archived_request_count,
            }

    # Sort by total_tokens descending, return top N
    sorted_models = sorted(by_model.values(), key=lambda m: m["total_tokens"], reverse=True)
    return sorted_models[:limit]


async def delete_user(db: AsyncSession, user_id: int) -> bool:
    """Hard-delete a user and every row that references them.

    No FK in the schema cascades, so each dependent table is handled
    explicitly, children before parents.  Content that must outlive its
    author — blog posts, the email log, and the admin audit trail
    (retained permanently by policy) — is detached (SET NULL) instead
    of deleted.

    On-disk files (chat attachments, gallery images, video assets,
    offloaded response/conversation artifacts) are removed best-effort
    after the DB deletes flush; a crash between flush and commit leaves
    rows gone on rollback but files already unlinked, which the readers
    tolerate (missing-file reads are best-effort everywhere).
    """
    from backend.app.db.models import ChatAttachment, ChatConversation, ChatMessage

    # (path, containment root) — each file is unlinked only if it resolves under
    # its declared storage root (chat vs video), never blindly by stored path.
    from backend.app.core.pathsafe import PathEscapeError, resolve_under
    from backend.app.settings import get_settings as _get_settings
    _settings = _get_settings()
    _chat_root = _settings.chat_files_path
    _video_root = _settings.video_storage_path
    file_paths: list[tuple[str, str]] = []

    # --- Chat (conversations -> messages -> attachments + files) ---
    conv_result = await db.execute(
        select(ChatConversation.id).where(ChatConversation.user_id == user_id)
    )
    conv_ids = [c for (c,) in conv_result.all()]
    att_result = await db.execute(
        select(ChatAttachment).where(ChatAttachment.user_id == user_id)
    )
    for att in att_result.scalars().all():
        if att.storage_path:
            file_paths.append((att.storage_path, _chat_root))
            file_paths.append((att.storage_path.replace(".jpg", "_medium.jpg"), _chat_root))
        if att.thumbnail_path:
            file_paths.append((att.thumbnail_path, _chat_root))
    await db.execute(delete(ChatAttachment).where(ChatAttachment.user_id == user_id))
    if conv_ids:
        await db.execute(
            delete(ChatMessage).where(ChatMessage.conversation_id.in_(conv_ids))
        )
        await db.execute(
            delete(ChatConversation).where(ChatConversation.id.in_(conv_ids))
        )

    # --- Video (shots -> jobs -> assets -> projects + files) ---
    asset_result = await db.execute(
        select(VideoAsset.storage_path, VideoAsset.poster_path).where(
            VideoAsset.user_id == user_id
        )
    )
    for storage_path, poster_path in asset_result.all():
        if storage_path:
            file_paths.append((storage_path, _video_root))
        if poster_path:
            file_paths.append((poster_path, _video_root))
    job_result = await db.execute(
        select(VideoJob.id).where(VideoJob.user_id == user_id)
    )
    job_ids = [j for (j,) in job_result.all()]
    if job_ids:
        await db.execute(delete(VideoShot).where(VideoShot.job_id.in_(job_ids)))
        await db.execute(delete(VideoJob).where(VideoJob.id.in_(job_ids)))
    await db.execute(delete(VideoAsset).where(VideoAsset.user_id == user_id))
    await db.execute(delete(VideoProject).where(VideoProject.user_id == user_id))

    # --- Mesh jobs (rows now; the user's mesh directory after the flush) ---
    await db.execute(delete(MeshJob).where(MeshJob.user_id == user_id))

    # --- Image gallery (paths are relative to the artifact store) ---
    img_result = await db.execute(
        select(UserImage.storage_path).where(UserImage.user_id == user_id)
    )
    image_storage_paths = [p for (p,) in img_result.all() if p]
    await db.execute(delete(UserImage).where(UserImage.user_id == user_id))

    # --- Responses store (+ offloaded artifact dirs) ---
    from backend.app.services.responses_store import remove_artifacts

    sr_result = await db.execute(
        select(StoredResponse.response_id).where(
            StoredResponse.user_id == user_id,
            StoredResponse.offloaded_images.is_not(None),
        )
    )
    offloaded_response_ids = [r for (r,) in sr_result.all()]
    await db.execute(delete(StoredResponse).where(StoredResponse.user_id == user_id))

    # --- Conversations API (items -> conversations + artifact dirs) ---
    from backend.app.services.conversations_store import remove_conversation_artifacts

    capi_result = await db.execute(
        select(Conversation.id, Conversation.conversation_id).where(
            Conversation.user_id == user_id
        )
    )
    capi_rows = capi_result.all()
    if capi_rows:
        capi_pks = [pk for pk, _ in capi_rows]
        await db.execute(
            delete(ConversationItem).where(
                ConversationItem.conversation_pk.in_(capi_pks)
            )
        )
        await db.execute(delete(Conversation).where(Conversation.id.in_(capi_pks)))

    # --- Key promotion requests and device links ---
    await db.execute(
        delete(ServiceKeyRequest).where(ServiceKeyRequest.user_id == user_id)
    )
    await db.execute(
        delete(PaidKeyRequest).where(PaidKeyRequest.user_id == user_id)
    )
    await db.execute(
        delete(DeviceLinkRequest).where(DeviceLinkRequest.user_id == user_id)
    )

    # --- Billing ledger: the charges outlive the account ---
    # Record who they belong to before the reference goes, so a month that is
    # billed after the deletion still names the person.
    owner = (
        await db.execute(select(User.username, User.email).where(User.id == user_id))
    ).first()
    if owner is not None:
        await db.execute(
            update(PaidUsage)
            .where(PaidUsage.user_id == user_id)
            .values(user_id=None, billed_to=f"{owner.username} <{owner.email}>")
        )
    await db.execute(
        update(PaidUsage)
        .where(
            PaidUsage.api_key_id.in_(select(ApiKey.id).where(ApiKey.user_id == user_id))
        )
        .values(api_key_id=None)
    )

    # --- Detach references that must survive the user ---
    await db.execute(
        update(BlogPost)
        .where(BlogPost.author_id == user_id)
        .values(author_id=None)
    )
    await db.execute(
        update(EmailLog).where(EmailLog.sent_by == user_id).values(sent_by=None)
    )
    await db.execute(
        update(AdminAuditLog)
        .where(AdminAuditLog.user_id == user_id)
        .values(user_id=None)
    )
    await db.execute(
        update(DlpAlert).where(DlpAlert.user_id == user_id).values(user_id=None)
    )
    # Web-search logs are audit records too: what was sent to a third party
    # stays on the record after the account that sent it is gone.
    await db.execute(
        update(WebSearchLog)
        .where(WebSearchLog.user_id == user_id)
        .values(user_id=None)
    )
    await db.execute(
        update(DlpAlert)
        .where(DlpAlert.acknowledged_by == user_id)
        .values(acknowledged_by=None)
    )
    # Reviewer/actor references on OTHER users' rows: rows where this
    # user was the approving admin, not the owner.
    await db.execute(
        update(ApiKey)
        .where(ApiKey.promoted_by == user_id)
        .values(promoted_by=None)
    )
    await db.execute(
        update(QuotaRequest)
        .where(QuotaRequest.reviewed_by == user_id)
        .values(reviewed_by=None)
    )
    await db.execute(
        update(ServiceKeyRequest)
        .where(ServiceKeyRequest.reviewed_by == user_id)
        .values(reviewed_by=None)
    )
    await db.execute(
        update(PaidKeyRequest)
        .where(PaidKeyRequest.reviewed_by == user_id)
        .values(reviewed_by=None)
    )
    await db.execute(
        update(AllowedDeviceApp)
        .where(AllowedDeviceApp.created_by == user_id)
        .values(created_by=None)
    )
    # Deleting the admin who registered an app must not delete the app —
    # it is shared infrastructure, and its users' keys depend on it.
    await db.execute(
        update(App).where(App.created_by == user_id).values(created_by=None)
    )

    # --- Inference audit trail (children of requests, then requests) ---
    req_result = await db.execute(
        select(Request.id).where(Request.user_id == user_id)
    )
    request_ids = [r for (r,) in req_result.all()]
    if request_ids:
        # DLP alerts are audit records: keep them, drop the request ref.
        await db.execute(
            update(DlpAlert)
            .where(DlpAlert.request_id.in_(request_ids))
            .values(request_id=None)
        )
        await db.execute(
            update(WebSearchLog)
            .where(WebSearchLog.request_id.in_(request_ids))
            .values(request_id=None)
        )
        await db.execute(
            delete(SchedulerDecision).where(
                SchedulerDecision.request_id.in_(request_ids)
            )
        )
        await db.execute(
            delete(Response).where(Response.request_id.in_(request_ids))
        )
        await db.execute(
            delete(Artifact).where(Artifact.request_id.in_(request_ids))
        )
    await db.execute(delete(Request).where(Request.user_id == user_id))

    # --- Keys, quotas, the user row ---
    # The key rows go, but the searches they made stay in the audit log.
    await db.execute(
        update(WebSearchLog)
        .where(
            WebSearchLog.api_key_id.in_(
                select(ApiKey.id).where(ApiKey.user_id == user_id)
            )
        )
        .values(api_key_id=None)
    )
    await db.execute(delete(ApiKey).where(ApiKey.user_id == user_id))
    await db.execute(delete(Quota).where(Quota.user_id == user_id))
    await db.execute(delete(QuotaRequest).where(QuotaRequest.user_id == user_id))

    result = await db.execute(delete(User).where(User.id == user_id))
    await db.flush()

    if result.rowcount > 0:
        # Best-effort file cleanup once the DB deletes have flushed.
        import os

        for path, root in file_paths:
            try:
                safe = resolve_under(root, path)
                if os.path.exists(safe):
                    os.remove(safe)
            except (OSError, PathEscapeError):
                pass
        if image_storage_paths:
            from backend.app.storage.artifacts import get_artifact_storage

            storage = get_artifact_storage()
            for rel_path in image_storage_paths:
                try:
                    await storage.delete(rel_path)
                except OSError:
                    pass
        for response_id in offloaded_response_ids:
            try:
                remove_artifacts(response_id)
            except OSError:
                pass
        for _, conversation_id in capi_rows:
            try:
                remove_conversation_artifacts(conversation_id)
            except OSError:
                pass
        try:
            import shutil

            mesh_user_dir = os.path.join(_settings.mesh_storage_path, str(user_id))
            safe_dir = resolve_under(_settings.mesh_storage_path, mesh_user_dir)
            if os.path.isdir(safe_dir):
                shutil.rmtree(safe_dir, ignore_errors=True)
        except (OSError, PathEscapeError):
            pass

    return result.rowcount > 0


# API Key CRUD
async def get_api_key_by_hash(db: AsyncSession, key_hash: str) -> Optional[ApiKey]:
    """Get API key by hash with user and group eagerly loaded."""
    result = await db.execute(
        select(ApiKey)
        .options(selectinload(ApiKey.user).selectinload(User.group))
        .where(ApiKey.key_hash == key_hash)
    )
    return result.scalar_one_or_none()


async def get_api_key_by_prefix(db: AsyncSession, key_prefix: str) -> Optional[ApiKey]:
    """Get API key by prefix (for identification)."""
    result = await db.execute(
        select(ApiKey)
        .options(selectinload(ApiKey.user).selectinload(User.group))
        .where(ApiKey.key_prefix == key_prefix)
    )
    return result.scalar_one_or_none()


async def get_api_key_by_sha256(db: AsyncSession, key_sha256: str) -> Optional[ApiKey]:
    """Get API key by SHA-256 digest with user and group eagerly loaded."""
    result = await db.execute(
        select(ApiKey)
        .options(selectinload(ApiKey.user).selectinload(User.group))
        .where(ApiKey.key_sha256 == key_sha256)
    )
    return result.scalar_one_or_none()


async def create_api_key(
    db: AsyncSession,
    user_id: int,
    key_hash: str,
    key_prefix: str,
    name: str,
    expires_at: Optional[datetime] = None,
    key_sha256: Optional[str] = None,
) -> ApiKey:
    """Create a new API key."""
    api_key = ApiKey(
        user_id=user_id,
        key_hash=key_hash,
        key_sha256=key_sha256,
        key_prefix=key_prefix,
        name=name,
        expires_at=expires_at,
        status=ApiKeyStatus.ACTIVE,
    )
    db.add(api_key)
    await db.flush()
    return api_key


async def get_app_by_slug(db: AsyncSession, slug: str) -> Optional[App]:
    """Look up a registered app by its slug."""
    result = await db.execute(select(App).where(App.slug == slug))
    return result.scalar_one_or_none()


async def get_app_by_id(db: AsyncSession, app_id: int) -> Optional[App]:
    """Look up a registered app by id."""
    result = await db.execute(select(App).where(App.id == app_id))
    return result.scalar_one_or_none()


async def get_apps(db: AsyncSession) -> List[App]:
    """All registered apps, newest first."""
    result = await db.execute(select(App).order_by(App.created_at.desc()))
    return list(result.scalars().all())


async def create_app(
    db: AsyncSession,
    slug: str,
    name: str,
    description: Optional[str] = None,
    entra_client_id: Optional[str] = None,
    entra_tenant_id: Optional[str] = None,
    key_ttl_days: int = 30,
    created_by: Optional[int] = None,
) -> App:
    """Register an application. No credential is minted here."""
    app = App(
        slug=slug,
        name=name,
        description=description,
        entra_client_id=entra_client_id,
        entra_tenant_id=entra_tenant_id,
        key_ttl_days=key_ttl_days,
        created_by=created_by,
        status="active",
    )
    db.add(app)
    await db.flush()
    return app


async def delete_app(db: AsyncSession, app_id: int) -> bool:
    """Remove an app row.

    Callers must revoke and detach its keys first: api_keys.app_id is a foreign
    key, and those keys carry request history that should outlive the
    registration.
    """
    result = await db.execute(delete(App).where(App.id == app_id))
    await db.flush()
    return (result.rowcount or 0) > 0


async def get_active_app_user_key(
    db: AsyncSession, app_id: int, user_id: int
) -> Optional[ApiKey]:
    """Most recently issued live key this app holds for this user.

    Used to decide whether to hand back the existing credential or rotate.
    Expired rows are ignored rather than revoked: they fail the shared
    post-verify gate anyway, and leaving them lets the audit trail show what
    the app issued and when.
    """
    now = datetime.now(timezone.utc)
    result = await db.execute(
        select(ApiKey)
        .where(
            ApiKey.app_id == app_id,
            ApiKey.user_id == user_id,
            ApiKey.status == ApiKeyStatus.ACTIVE,
            ApiKey.expires_at.isnot(None),
            ApiKey.expires_at > now,
        )
        .order_by(ApiKey.expires_at.desc())
    )
    return result.scalars().first()


async def count_active_app_user_keys(
    db: AsyncSession, app_id: int, user_id: int
) -> int:
    """How many live keys this app currently holds for this user."""
    now = datetime.now(timezone.utc)
    result = await db.execute(
        select(func.count(ApiKey.id)).where(
            ApiKey.app_id == app_id,
            ApiKey.user_id == user_id,
            ApiKey.status == ApiKeyStatus.ACTIVE,
            ApiKey.expires_at.isnot(None),
            ApiKey.expires_at > now,
        )
    )
    return result.scalar() or 0


async def revoke_app_keys(
    db: AsyncSession, app_id: int, user_id: Optional[int] = None
) -> int:
    """Revoke an app's keys — all of them, or just one user's.

    Called when an app is disabled or deregistered, and when a user is
    deactivated: an app credential that outlives the thing that authorised it
    is how a revoked account keeps working.
    """
    stmt = update(ApiKey).where(
        ApiKey.app_id == app_id, ApiKey.status == ApiKeyStatus.ACTIVE
    )
    if user_id is not None:
        stmt = stmt.where(ApiKey.user_id == user_id)
    result = await db.execute(stmt.values(status=ApiKeyStatus.REVOKED))
    await db.flush()
    return result.rowcount or 0


# The canonical stored form of a provisioning credential's scope list.
# format_scopes sorts and joins, so the string is deterministic and an exact
# match cleanly separates an app's OWN credential from the per-user keys it
# mints, which carry "inference".
_APP_CREDENTIAL_SCOPES = format_scopes(APP_CREDENTIAL_SCOPES)


async def get_app_provision_keys(db: AsyncSession) -> Dict[int, ApiKey]:
    """The live provisioning credential for each app, keyed by app id."""
    result = await db.execute(
        select(ApiKey)
        .where(
            ApiKey.app_id.isnot(None),
            ApiKey.scopes == _APP_CREDENTIAL_SCOPES,
            ApiKey.status == ApiKeyStatus.ACTIVE,
        )
        .order_by(ApiKey.created_at.desc())
    )
    creds: Dict[int, ApiKey] = {}
    for key in result.scalars().all():
        creds.setdefault(key.app_id, key)
    return creds


async def get_app_key_stats(db: AsyncSession) -> Dict[int, dict]:
    """Per-app count of provisioned users and of their still-live keys."""
    now = datetime.now(timezone.utc)
    result = await db.execute(
        select(
            ApiKey.app_id,
            func.count(func.distinct(ApiKey.user_id)),
            func.sum(
                case(
                    (
                        and_(
                            ApiKey.status == ApiKeyStatus.ACTIVE,
                            or_(ApiKey.expires_at.is_(None), ApiKey.expires_at > now),
                        ),
                        1,
                    ),
                    else_=0,
                )
            ),
        )
        .where(ApiKey.app_id.isnot(None), ApiKey.scopes != _APP_CREDENTIAL_SCOPES)
        .group_by(ApiKey.app_id)
    )
    return {
        app_id: {"users": users or 0, "live_keys": int(live or 0)}
        for app_id, users, live in result.all()
    }


async def revoke_app_provision_keys(db: AsyncSession, app_id: int) -> int:
    """Revoke an app's own provisioning credentials, leaving user keys alone.

    Rotation revokes before it mints: an app holding two live provisioning
    credentials means a leaked one keeps working after the operator believes
    they replaced it.
    """
    result = await db.execute(
        update(ApiKey)
        .where(
            ApiKey.app_id == app_id,
            ApiKey.scopes == _APP_CREDENTIAL_SCOPES,
            ApiKey.status == ApiKeyStatus.ACTIVE,
        )
        .values(status=ApiKeyStatus.REVOKED)
    )
    await db.flush()
    return result.rowcount or 0


async def revoke_app_user_keys(db: AsyncSession, app_id: int) -> int:
    """Revoke the per-user keys an app minted, leaving its credential alone."""
    result = await db.execute(
        update(ApiKey)
        .where(
            ApiKey.app_id == app_id,
            ApiKey.scopes != _APP_CREDENTIAL_SCOPES,
            ApiKey.status == ApiKeyStatus.ACTIVE,
        )
        .values(status=ApiKeyStatus.REVOKED)
    )
    await db.flush()
    return result.rowcount or 0


async def detach_app_keys(db: AsyncSession, app_id: int) -> int:
    """Clear app_id on an app's keys so the app row can be removed.

    The keys are kept: the caller has already revoked them, and their request
    history is what explains what the app did.
    """
    result = await db.execute(
        update(ApiKey).where(ApiKey.app_id == app_id).values(app_id=None)
    )
    await db.flush()
    return result.rowcount or 0


async def get_unclassified_users(
    db: AsyncSession, limit: int = 50
) -> Tuple[List[User], int]:
    """Users whose group has not been settled from directory data yet.

    An id_token carries no jobTitle, so an account an app created lands in the
    default group until its owner signs in to MindRouter directly. Surfacing
    the backlog is what keeps that from being invisible.
    """
    total_result = await db.execute(
        select(func.count(User.id)).where(User.group_classified.is_(False))
    )
    total = total_result.scalar() or 0
    result = await db.execute(
        select(User)
        .options(selectinload(User.group))
        .where(User.group_classified.is_(False))
        .order_by(User.created_at.desc())
        .limit(limit)
    )
    return list(result.scalars().all()), total


async def get_user_api_keys(
    db: AsyncSession,
    user_id: int,
    include_revoked: bool = False,
    include_hidden: bool = False,
) -> List[ApiKey]:
    """Get a user's API keys.

    App-minted keys are excluded by default. Beyond not showing the user a
    credential they never chose, this matters because the dashboard's chat,
    image, and video pages call this and use the FIRST key returned to make
    requests on the user's behalf — with an app key in the list, web-UI traffic
    would be attributed to the app.
    """
    query = select(ApiKey).where(ApiKey.user_id == user_id)
    if not include_revoked:
        # Not-revoked, i.e. active OR expired: an expired key must still be
        # listed so its owner can Renew it.  Callers that need a key they can
        # actually USE (the chat/image/video pickers) go through
        # first_live_api_key(), never [0] of this list.
        query = query.where(ApiKey.status.in_([ApiKeyStatus.ACTIVE, ApiKeyStatus.EXPIRED]))
    if not include_hidden:
        query = query.where(ApiKey.hidden.is_(False))
    result = await db.execute(query)
    return list(result.scalars().all())


async def renew_api_key(
    db: AsyncSession,
    api_key_id: int,
    *,
    owner_user_id: int,
    expiry_days: int,
    max_active: Optional[int] = None,
) -> Optional[ApiKey]:
    """Renew the SAME key for another period (self-service).

    max_active: when set and the key is currently ``expired``, renewing is
        refused (ValueError("limit")) if the owner already has that many
        active keys — otherwise expire-then-renew would sidestep the per-group
        key cap that create enforces.

    The secret is untouched — integrations keep working — only ``expires_at``
    moves to now + expiry_days (the owner's group lifetime) and an ``expired``
    status flips back to ``active``.  Owner-scoped (the ownership check),
    non-service only (service keys never expire), and never a revoked key:
    revocation is a security action and must not be undone from here.

    Returns the renewed key, or None if no key matched the scope.
    """
    days = max(1, int(expiry_days))
    result = await db.execute(
        select(ApiKey).where(
            ApiKey.id == api_key_id,
            ApiKey.user_id == owner_user_id,
            ApiKey.is_service.is_(False),
            ApiKey.status.in_([ApiKeyStatus.ACTIVE, ApiKeyStatus.EXPIRED]),
        )
    )
    api_key = result.scalar_one_or_none()
    if api_key:
        if (
            max_active is not None
            and api_key.status == ApiKeyStatus.EXPIRED
            and await count_user_active_api_keys(db, owner_user_id) >= max_active
        ):
            raise ValueError("limit")
        api_key.expires_at = datetime.now(timezone.utc) + timedelta(days=days)
        api_key.status = ApiKeyStatus.ACTIVE
        # Re-arm expiry reminders: the new period gets its own early/urgent emails.
        api_key.reminder_early_sent_at = None
        api_key.reminder_urgent_sent_at = None
        await db.flush()
    return api_key


async def expire_overdue_api_keys(db: AsyncSession) -> int:
    """Flip active non-service keys whose ``expires_at`` has passed to
    ``status = expired``.

    Expiry used to be evaluated only lazily at use time, so the status column
    lied (``active``) for every overdue key and any reader that filtered on
    status alone — the dashboard's key pickers — kept accepting them.  Rows
    are kept (request history references them); the user can Renew.
    """
    now = datetime.now(timezone.utc)
    result = await db.execute(
        update(ApiKey)
        .where(
            ApiKey.is_service.is_(False),
            ApiKey.status == ApiKeyStatus.ACTIVE,
            ApiKey.expires_at.isnot(None),
            ApiKey.expires_at < now,
        )
        .values(status=ApiKeyStatus.EXPIRED)
        .execution_options(synchronize_session=False)
    )
    await db.flush()
    return result.rowcount or 0


async def revoke_api_key(
    db: AsyncSession,
    api_key_id: int,
    *,
    owner_user_id: Optional[int] = None,
    allow_service: bool = True,
) -> Optional[ApiKey]:
    """Revoke an API key, optionally scoped to an owner.

    owner_user_id: when set, only a key belonging to that user is
        revoked (self-service callers MUST pass this — it is the
        ownership check).
    allow_service: when False, service keys are excluded (self-service
        revocation of service keys goes through the two-step
        request/approve flow instead).

    Returns the revoked key, or None if no key matched the scope.
    """
    query = select(ApiKey).where(ApiKey.id == api_key_id)
    if owner_user_id is not None:
        query = query.where(ApiKey.user_id == owner_user_id)
    if not allow_service:
        query = query.where(ApiKey.is_service.is_(False))
    result = await db.execute(query)
    api_key = result.scalar_one_or_none()
    if api_key:
        api_key.status = ApiKeyStatus.REVOKED
        await db.flush()
    return api_key


async def get_api_key_by_id(db: AsyncSession, api_key_id: int) -> Optional[ApiKey]:
    """Get an API key by its primary key ID."""
    result = await db.execute(select(ApiKey).where(ApiKey.id == api_key_id))
    return result.scalar_one_or_none()


async def count_api_key_references(db: AsyncSession, api_key_id: int) -> Dict[str, int]:
    """Count audit/state rows that reference an API key.

    A key with any such rows cannot be hard-deleted without destroying
    audit history — callers should revoke instead.
    """
    counts: Dict[str, int] = {}
    for label, model, column in (
        ("requests", Request, Request.api_key_id),
        ("stored_responses", StoredResponse, StoredResponse.api_key_id),
        ("conversations", Conversation, Conversation.api_key_id),
        ("video_jobs", VideoJob, VideoJob.api_key_id),
        ("mesh_jobs", MeshJob, MeshJob.api_key_id),
        ("paid_usage", PaidUsage, PaidUsage.api_key_id),
    ):
        result = await db.execute(
            select(func.count()).select_from(model).where(column == api_key_id)
        )
        n = result.scalar() or 0
        if n:
            counts[label] = n
    return counts


async def delete_api_key(db: AsyncSession, api_key_id: int) -> bool:
    """Hard-delete an API key row (caller must have checked references).

    Promotion-request rows are key-lifecycle metadata and go with the
    key; audit rows (requests etc.) must be absent — see
    count_api_key_references.
    """
    await db.execute(
        delete(ServiceKeyRequest).where(ServiceKeyRequest.api_key_id == api_key_id)
    )
    await db.execute(
        delete(PaidKeyRequest).where(PaidKeyRequest.api_key_id == api_key_id)
    )
    await db.execute(
        delete(DeviceLinkRequest).where(DeviceLinkRequest.api_key_id == api_key_id)
    )
    result = await db.execute(delete(ApiKey).where(ApiKey.id == api_key_id))
    await db.flush()
    return result.rowcount > 0


async def update_api_key_usage(db: AsyncSession, api_key_id: int) -> None:
    """Update API key last used timestamp and usage count by one use."""
    await add_api_key_usage(db, api_key_id, 1)


async def add_api_key_usage(
    db: AsyncSession, api_key_id: int, count: int,
    lock_wait_seconds: Optional[int] = None,
) -> None:
    """Add ``count`` uses to a key and stamp last_used_at.

    Atomic UPDATE (no ORM load). Request accounting does not call this inline
    any more: services/key_usage.py batches uses and writes them in short
    transactions of their own, so a busy key's row lock never holds up a
    request's accounting write.

    ``lock_wait_seconds`` bounds the row-lock wait for THIS statement only
    (MariaDB ``SET STATEMENT ... FOR``), so the pooled connection keeps the
    server default for whoever uses it next.
    """
    if lock_wait_seconds is not None:
        from sqlalchemy import text

        await db.execute(
            text(
                "SET STATEMENT innodb_lock_wait_timeout = :wait FOR "
                "UPDATE api_keys SET last_used_at = NOW(), "
                "usage_count = usage_count + :count, updated_at = NOW() "
                "WHERE id = :id"
            ),
            {"wait": int(lock_wait_seconds), "count": int(count), "id": api_key_id},
        )
        return
    await db.execute(
        update(ApiKey)
        .where(ApiKey.id == api_key_id)
        .values(
            last_used_at=func.now(),
            usage_count=ApiKey.usage_count + count,
        )
    )


# Quota CRUD
async def get_user_quota(db: AsyncSession, user_id: int) -> Optional[Quota]:
    """Get quota for a user."""
    result = await db.execute(select(Quota).where(Quota.user_id == user_id))
    return result.scalar_one_or_none()


async def create_quota(
    db: AsyncSession,
    user_id: int,
    rpm_limit: int,
) -> Quota:
    """Create quota for a user and initialise Redis counter to 0."""
    quota = Quota(
        user_id=user_id,
        rpm_limit=rpm_limit,
    )
    db.add(quota)
    await db.flush()

    # Ensure Redis starts at 0 — prevents inheriting stale keys from
    # a previous database that used the same user_id.
    from backend.app.core.redis_client import set_tokens, is_available
    if is_available():
        await set_tokens(user_id, 0)

    return quota


async def update_quota_usage(
    db: AsyncSession, user_id: int, tokens_used: int
) -> None:
    """Update quota token usage in DB (Redis increment happens post-commit).

    The caller must call ``incr_quota_redis(user_id, tokens_used)`` **after**
    a successful ``db.commit()`` to avoid drift between Redis and the ledger.
    When Redis is unavailable, the period counter is also incremented in the
    DB and commits with the rest of the transaction.

    lifetime_tokens_used is always incremented in the DB regardless of Redis
    availability — it is a monotonic counter that never resets.

    Atomic ``SET x = x + n`` on purpose: the quotas row is the hottest row a
    bursty single user touches, and the previous SELECT-then-flush pattern
    made concurrent completion transactions deadlock (MariaDB 1213) — which
    aborted the whole completion write. No row load, no read-modify-write
    window. (The completion writers no longer touch api_keys at all — see
    services/key_usage.py — so there is no cross-row ordering to keep.)
    """
    from backend.app.core.redis_client import is_available

    values = {"lifetime_tokens_used": Quota.lifetime_tokens_used + tokens_used}
    if not is_available():
        # Fallback: also increment the period counter in the DB
        values["tokens_used"] = Quota.tokens_used + tokens_used

    await db.execute(
        update(Quota).where(Quota.user_id == user_id).values(**values)
    )


async def incr_quota_redis(user_id: int, tokens_used: int) -> None:
    """Increment quota counter in Redis.  Call only after db.commit() succeeds."""
    from backend.app.core.redis_client import incr_tokens, is_available

    if is_available():
        await incr_tokens(user_id, tokens_used)


async def reset_quota_if_needed(db: AsyncSession, user_id: int) -> Optional[Quota]:
    """Reset quota if period has expired."""
    result = await db.execute(select(Quota).where(Quota.user_id == user_id))
    quota = result.scalar_one_or_none()
    if quota:
        period_end = _ensure_aware(quota.budget_period_start) + timedelta(days=quota.budget_period_days)
        if datetime.now(timezone.utc) >= period_end:
            quota.budget_period_start = datetime.now(timezone.utc)
            quota.tokens_used = 0
            await db.flush()
            # Commit the rollover HERE, in its own short transaction (an
            # explicit exception to the caller-commits convention). Every
            # caller goes on to INSERT a requests / web_search_logs row in the
            # same session, and that INSERT takes FK S locks on api_keys. The
            # completion writers no longer take X on api_keys (2.9.95), so
            # S/S cannot deadlock any more; committing here still keeps the
            # X(quotas) hold short instead of spanning the INSERT.
            await db.commit()
            # Also reset Redis counter if available
            from backend.app.core.redis_client import reset_tokens, is_available
            if is_available():
                await reset_tokens(user_id)
    return quota


# Node CRUD
async def create_node(
    db: AsyncSession,
    name: str,
    hostname: Optional[str] = None,
    sidecar_url: Optional[str] = None,
    sidecar_key: Optional[str] = None,
) -> Node:
    """Create a new node."""
    node = Node(
        name=name,
        hostname=hostname,
        sidecar_url=sidecar_url,
        sidecar_key=sidecar_key,
        status=NodeStatus.UNKNOWN,
    )
    db.add(node)
    await db.flush()
    return node


async def get_node_by_id(db: AsyncSession, node_id: int) -> Optional[Node]:
    """Get node by ID."""
    result = await db.execute(select(Node).where(Node.id == node_id))
    return result.scalar_one_or_none()


async def get_node_by_name(db: AsyncSession, name: str) -> Optional[Node]:
    """Get node by name."""
    result = await db.execute(select(Node).where(Node.name == name))
    return result.scalar_one_or_none()


async def get_all_nodes(db: AsyncSession) -> List[Node]:
    """Get all nodes."""
    result = await db.execute(select(Node))
    return list(result.scalars().all())


async def update_node_hardware(
    db: AsyncSession,
    node_id: int,
    gpu_count: Optional[int] = None,
    driver_version: Optional[str] = None,
    cuda_version: Optional[str] = None,
    sidecar_version: Optional[str] = None,
    server_power_watts: Optional[int] = None,
) -> Optional[Node]:
    """Update node hardware info from sidecar."""
    result = await db.execute(select(Node).where(Node.id == node_id))
    node = result.scalar_one_or_none()
    if node:
        if gpu_count is not None:
            node.gpu_count = gpu_count
        if driver_version is not None:
            node.driver_version = driver_version
        if cuda_version is not None:
            node.cuda_version = cuda_version
        if sidecar_version is not None:
            node.sidecar_version = sidecar_version
        if server_power_watts is not None:
            node.server_power_watts = server_power_watts
        await db.flush()
    return node


async def update_node_status(
    db: AsyncSession,
    node_id: int,
    status: NodeStatus,
) -> Optional[Node]:
    """Update node status."""
    result = await db.execute(select(Node).where(Node.id == node_id))
    node = result.scalar_one_or_none()
    if node:
        node.status = status
        await db.flush()
    return node


_TELEMETRY_DELETE_BATCH = 10000


async def _delete_telemetry_in_batches(db: AsyncSession, model, condition) -> None:
    """Delete one node's or backend's raw telemetry in committed LIMIT batches.

    At a 90-day Tier 1 that is millions of rows: one DELETE would hold their
    row locks in a single transaction while the poller keeps inserting, and
    the ORM cascade would load every row into memory first.
    """
    while True:
        deleted = (
            await db.execute(
                delete(model)
                .where(condition)
                .with_dialect_options(mysql_limit=_TELEMETRY_DELETE_BATCH)
            )
        ).rowcount or 0
        await db.commit()
        if deleted < _TELEMETRY_DELETE_BATCH:
            return


async def delete_node(db: AsyncSession, node_id: int) -> bool:
    """Delete a node. Fails if backends still reference it."""
    # Check for backends referencing this node
    result = await db.execute(
        select(Backend).where(Backend.node_id == node_id).limit(1)
    )
    if result.scalar_one_or_none():
        return False

    # Bulk-delete the node's raw telemetry first, in committed batches.  Left to
    # the ORM cascade below, every reading (millions at a 90-day Tier 1) is
    # loaded into memory just to be deleted.  Averages already in the archive
    # are kept; readings not yet averaged (the last ~hour) go with the node.
    device_ids = list(
        (await db.execute(select(GPUDevice.id).where(GPUDevice.node_id == node_id)))
        .scalars()
        .all()
    )
    if device_ids:
        await _delete_telemetry_in_batches(
            db, GPUDeviceTelemetry, GPUDeviceTelemetry.gpu_device_id.in_(device_ids)
        )
    await _delete_telemetry_in_batches(db, NodeTelemetry, NodeTelemetry.node_id == node_id)

    # Delete GPU devices on this node (their telemetry is already gone)
    gpu_result = await db.execute(
        select(GPUDevice).where(GPUDevice.node_id == node_id)
    )
    for device in gpu_result.scalars().all():
        await db.delete(device)

    result = await db.execute(select(Node).where(Node.id == node_id))
    node = result.scalar_one_or_none()
    if node:
        await db.delete(node)
        await db.flush()
        return True
    return False


# Backend CRUD
async def get_backend_by_id(db: AsyncSession, backend_id: int) -> Optional[Backend]:
    """Get backend by ID."""
    result = await db.execute(
        select(Backend)
        .options(selectinload(Backend.models), selectinload(Backend.node))
        .where(Backend.id == backend_id)
    )
    return result.scalar_one_or_none()


async def get_backend_by_name(db: AsyncSession, name: str) -> Optional[Backend]:
    """Get backend by name."""
    result = await db.execute(select(Backend).where(Backend.name == name))
    return result.scalar_one_or_none()


async def get_backend_by_url(db: AsyncSession, url: str) -> Optional[Backend]:
    """Get backend by URL."""
    result = await db.execute(select(Backend).where(Backend.url == url))
    return result.scalar_one_or_none()


async def get_healthy_backends(
    db: AsyncSession, engine: Optional[BackendEngine] = None
) -> List[Backend]:
    """Get all healthy backends."""
    query = select(Backend).where(Backend.status == BackendStatus.HEALTHY)
    if engine:
        query = query.where(Backend.engine == engine)
    result = await db.execute(query.options(selectinload(Backend.models), selectinload(Backend.node)))
    return list(result.scalars().all())


async def get_all_backends(db: AsyncSession) -> List[Backend]:
    """Get all backends."""
    result = await db.execute(
        select(Backend).options(selectinload(Backend.models), selectinload(Backend.node))
    )
    return list(result.scalars().all())


async def get_backends_by_engine(
    db: AsyncSession,
    engine,
    healthy_only: bool = False,
) -> List[Backend]:
    """Get all backends for a given engine type, ordered by id.

    Accepts either a BackendEngine member or its raw string value (e.g. the
    BackendEngine.DLP enum or the literal "dlp"). When healthy_only is True,
    restricts to backends whose status is HEALTHY.
    """
    # Normalise a raw string value ("dlp") to the BackendEngine member so the
    # comparison is unambiguous regardless of how the caller expressed it.
    if not isinstance(engine, BackendEngine):
        engine = BackendEngine(engine)

    query = select(Backend).where(Backend.engine == engine)
    if healthy_only:
        query = query.where(Backend.status == BackendStatus.HEALTHY)
    query = query.order_by(Backend.id)

    result = await db.execute(
        query.options(selectinload(Backend.models), selectinload(Backend.node))
    )
    return list(result.scalars().all())


async def get_decision_servers(db: AsyncSession) -> list:
    """(id, url, status) of every backend with engine ``decision``. Lean on
    purpose: /v1/systemone asks on each upstream request."""
    result = await db.execute(
        select(Backend.id, Backend.url, Backend.status).where(Backend.engine == BackendEngine.DECISION)
    )
    return [(row[0], row[1], row[2]) for row in result.all()]


async def get_matting_servers(db: AsyncSession) -> list:
    """(id, url, status) of every backend with engine ``matting``. Lean on
    purpose: the images path asks on each transparent-background request."""
    result = await db.execute(
        select(Backend.id, Backend.url, Backend.status).where(Backend.engine == BackendEngine.MATTING)
    )
    return [(row[0], row[1], row[2]) for row in result.all()]


async def get_extract_servers(db: AsyncSession) -> list:
    """(id, url, status) of every backend with engine ``extract``. Lean on
    purpose: /v1/systemone/extract asks on each request."""
    result = await db.execute(
        select(Backend.id, Backend.url, Backend.status).where(Backend.engine == BackendEngine.EXTRACT)
    )
    return [(row[0], row[1], row[2]) for row in result.all()]


async def create_backend(
    db: AsyncSession,
    name: str,
    url: str,
    engine: BackendEngine,
    max_concurrent: int = 4,
    gpu_memory_gb: Optional[float] = None,
    gpu_type: Optional[str] = None,
    node_id: Optional[int] = None,
    gpu_indices: Optional[list] = None,
    api_key: Optional[str] = None,
) -> Backend:
    """Register a new backend."""
    backend = Backend(
        name=name,
        url=url,
        engine=engine,
        max_concurrent=max_concurrent,
        gpu_memory_gb=gpu_memory_gb,
        gpu_type=gpu_type,
        node_id=node_id,
        gpu_indices=gpu_indices,
        api_key=api_key or None,
        status=BackendStatus.UNKNOWN,
    )
    db.add(backend)
    await db.flush()
    return backend


async def update_backend_status(
    db: AsyncSession,
    backend_id: int,
    status: BackendStatus,
    version: Optional[str] = None,
) -> Optional[Backend]:
    """Update backend health status."""
    result = await db.execute(select(Backend).where(Backend.id == backend_id))
    backend = result.scalar_one_or_none()
    if backend:
        backend.status = status
        backend.last_health_check = datetime.now(timezone.utc)
        if version:
            backend.version = version
        if status == BackendStatus.HEALTHY:
            backend.consecutive_failures = 0
            backend.last_success = datetime.now(timezone.utc)
        else:
            backend.consecutive_failures += 1
        await db.flush()
    return backend


async def update_backend(
    db: AsyncSession,
    backend_id: int,
    name: Optional[str] = None,
    url: Optional[str] = None,
    engine: Optional[BackendEngine] = None,
    max_concurrent: Optional[int] = None,
    gpu_memory_gb: Optional[float] = None,
    gpu_type: Optional[str] = None,
    priority: Optional[int] = None,
    node_id: Optional[int] = None,
    gpu_indices: Optional[list] = None,
    api_key: Optional[str] = None,
    _clear_fields: Optional[list] = None,
) -> Optional[Backend]:
    """Update editable fields on a backend.

    Only non-None kwargs are applied. To explicitly clear a nullable field,
    include its name in _clear_fields (e.g. _clear_fields=["gpu_memory_gb"]).
    """
    result = await db.execute(
        select(Backend)
        .options(selectinload(Backend.models), selectinload(Backend.node))
        .where(Backend.id == backend_id)
    )
    backend = result.scalar_one_or_none()
    if not backend:
        return None

    clear = set(_clear_fields or [])

    if name is not None:
        backend.name = name
    if url is not None:
        backend.url = url
    if engine is not None:
        if engine != backend.engine:
            # Engine changed. Drop the old model rows so the backend
            # re-discovers from a clean slate — otherwise converting an
            # inference backend to a model-less engine (DLP) would leave stale
            # Model rows that keep it routable / catalog-visible.
            await db.execute(delete(Model).where(Model.backend_id == backend_id))
        backend.engine = engine
    if max_concurrent is not None:
        backend.max_concurrent = max_concurrent
    if gpu_memory_gb is not None:
        backend.gpu_memory_gb = gpu_memory_gb
    elif "gpu_memory_gb" in clear:
        backend.gpu_memory_gb = None
    if gpu_type is not None:
        backend.gpu_type = gpu_type
    elif "gpu_type" in clear:
        backend.gpu_type = None
    if priority is not None:
        backend.priority = priority
    if node_id is not None:
        backend.node_id = node_id
    elif "node_id" in clear:
        backend.node_id = None
    if gpu_indices is not None:
        backend.gpu_indices = gpu_indices
    elif "gpu_indices" in clear:
        backend.gpu_indices = None
    if api_key is not None:
        backend.api_key = api_key
    elif "api_key" in clear:
        backend.api_key = None

    await db.flush()
    return backend


async def update_node(
    db: AsyncSession,
    node_id: int,
    name: Optional[str] = None,
    hostname: Optional[str] = None,
    sidecar_url: Optional[str] = None,
    sidecar_key: Optional[str] = None,
    _clear_fields: Optional[list] = None,
) -> Optional[Node]:
    """Update editable fields on a node.

    Only non-None kwargs are applied. To explicitly clear a nullable field,
    include its name in _clear_fields.
    """
    result = await db.execute(select(Node).where(Node.id == node_id))
    node = result.scalar_one_or_none()
    if not node:
        return None

    clear = set(_clear_fields or [])

    if name is not None:
        node.name = name
    if hostname is not None:
        node.hostname = hostname
    elif "hostname" in clear:
        node.hostname = None
    if sidecar_url is not None:
        node.sidecar_url = sidecar_url
    elif "sidecar_url" in clear:
        node.sidecar_url = None
    if sidecar_key is not None:
        node.sidecar_key = sidecar_key
    elif "sidecar_key" in clear:
        node.sidecar_key = None

    await db.flush()
    return node


async def delete_backend(db: AsyncSession, backend_id: int) -> bool:
    """Delete a backend and its associated data."""
    # Its raw telemetry first, in committed batches (see delete_node).
    # Averages already in the archive are kept.
    await _delete_telemetry_in_batches(
        db, BackendTelemetry, BackendTelemetry.backend_id == backend_id
    )
    # Bulk-delete the other child rows with NOT NULL FK
    await db.execute(
        delete(Model).where(Model.backend_id == backend_id)
    )
    await db.execute(
        delete(SchedulerDecision).where(SchedulerDecision.selected_backend_id == backend_id)
    )

    # Null out nullable FK references (preserve request / video history)
    await db.execute(
        update(Request).where(Request.backend_id == backend_id).values(backend_id=None)
    )
    await db.execute(
        update(VideoShot).where(VideoShot.backend_id == backend_id).values(backend_id=None)
    )
    await db.execute(
        update(MeshJob).where(MeshJob.backend_id == backend_id).values(backend_id=None)
    )

    # Delete the backend
    result = await db.execute(select(Backend).where(Backend.id == backend_id))
    backend = result.scalar_one_or_none()
    if backend:
        await db.delete(backend)
        await db.flush()
        return True
    return False


async def update_backend_concurrency(
    db: AsyncSession, backend_id: int, delta: int
) -> Optional[Backend]:
    """Update backend concurrent request count."""
    result = await db.execute(select(Backend).where(Backend.id == backend_id))
    backend = result.scalar_one_or_none()
    if backend:
        backend.current_concurrent = max(0, backend.current_concurrent + delta)
        await db.flush()
    return backend


async def update_backend_latency_ema(
    db: AsyncSession,
    backend_id: int,
    latency_ema_ms: Optional[float],
    ttft_ema_ms: Optional[float],
    throughput_score: float,
) -> None:
    """Persist latency EMA and derived throughput_score to the backend row."""
    await db.execute(
        update(Backend)
        .where(Backend.id == backend_id)
        .values(
            latency_ema_ms=latency_ema_ms,
            ttft_ema_ms=ttft_ema_ms,
            throughput_score=throughput_score,
        )
    )


async def update_backend_circuit_breaker(
    db: AsyncSession,
    backend_id: int,
    live_failure_count: int,
    circuit_open_until: Optional[datetime] = None,
) -> None:
    """Persist circuit breaker state."""
    await db.execute(
        update(Backend)
        .where(Backend.id == backend_id)
        .values(
            live_failure_count=live_failure_count,
            circuit_open_until=circuit_open_until,
        )
    )


# Model CRUD
async def mark_model_loaded(db: AsyncSession, backend_id: int, model_name: str) -> None:
    """Mark a model as loaded on a backend (called after successful inference).

    This bridges the gap between 30-second discovery polls so the scheduler
    knows the model is warm and can prefer this backend for the next request.
    """
    result = await db.execute(
        select(Model).where(
            and_(Model.backend_id == backend_id, Model.name == model_name)
        )
    )
    model = result.scalar_one_or_none()
    if model and not model.is_loaded:
        model.is_loaded = True
        await db.flush()


async def get_models_for_backend(db: AsyncSession, backend_id: int) -> List[Model]:
    """Get all models for a backend."""
    result = await db.execute(
        select(Model).where(Model.backend_id == backend_id)
    )
    return list(result.scalars().all())


async def get_backends_with_model(
    db: AsyncSession,
    model_name: str,
    modality: Optional[Modality] = None,
) -> List[Backend]:
    """Get backends that have a specific model."""
    query = (
        select(Backend)
        .join(Model)
        .where(
            and_(
                Model.name == model_name,
                Backend.status == BackendStatus.HEALTHY,
                # Model-less engines (DLP, decision servers) serve no chat inference and
                # must never be routable, even if a stale Model row survives an engine change.
                Backend.engine.notin_(MODELLESS_ENGINES),
            )
        )
    )
    if modality:
        # An admin-set modality_override wins over the discovery heuristic
        # (migration 100): e.g. an Ollama-served FLUX/Klein model tagged
        # image_generation routes to /v1/images/generations.
        query = query.where(
            or_(Model.modality_override == modality, Model.modality == modality)
        )
    result = await db.execute(query.options(selectinload(Backend.models)))
    return list(result.scalars().all())


async def get_model_backend_statuses(
    db: AsyncSession, model_name: str, modality: Optional[Modality] = None
) -> set:
    """Statuses of every backend carrying this model, healthy or not.

    The same name / modality / model-less-engine filter as
    ``get_backends_with_model``, without its HEALTHY condition, so anything
    routable shows up here.  Empty means the fleet does not have the model
    (for this modality).  Routing uses it to tell an unknown name (404) from
    a model whose backends may come back (wait briefly) from one an admin
    took out of service (answer at once).
    """
    conditions = [
        Model.name == model_name,
        Backend.engine.notin_(MODELLESS_ENGINES),
    ]
    if modality:
        # Same override-wins rule as get_backends_with_model (migration 100).
        conditions.append(
            or_(Model.modality_override == modality, Model.modality == modality)
        )
    result = await db.execute(
        select(Backend.status)
        .join(Model, Model.backend_id == Backend.id)
        .where(and_(*conditions))
        .distinct()
    )
    return {status for (status,) in result.all()}


async def get_servable_video_models(db: AsyncSession) -> List[str]:
    """Video models with at least one healthy video backend right now, by name.

    The video runner claims only jobs for these, and the Video tab offers only
    these: a disabled or restarting backend's model is neither picked up nor
    offered."""
    result = await db.execute(
        select(Model.name)
        .join(Backend, Backend.id == Model.backend_id)
        .where(
            and_(
                Backend.engine == BackendEngine.VIDEO,
                Backend.status == BackendStatus.HEALTHY,
                Model.modality == Modality.VIDEO_GENERATION,
            )
        )
        .distinct()
        .order_by(Model.name)
    )
    return [name for (name,) in result.all()]


async def get_servable_mesh_models(db: AsyncSession) -> List[str]:
    """Mesh models with at least one healthy mesh backend right now, by name.

    The mesh runner claims only jobs for these, and the 3D tab offers only
    these (the video equivalent is get_servable_video_models)."""
    result = await db.execute(
        select(Model.name)
        .join(Backend, Backend.id == Model.backend_id)
        .where(
            and_(
                Backend.engine == BackendEngine.MESH,
                Backend.status == BackendStatus.HEALTHY,
                Model.modality == Modality.MESH_GENERATION,
            )
        )
        .distinct()
        .order_by(Model.name)
    )
    return [name for (name,) in result.all()]


async def get_mesh_model_backends(db: AsyncSession) -> Dict[str, List[int]]:
    """Healthy mesh backends per model: {model name: [backend ids]}. Each mesh
    worker runs one job at a time, so this is each model's capacity; the mesh
    runner keeps one job per backend (two workers on one GPU = two at once)."""
    result = await db.execute(
        select(Model.name, Backend.id)
        .join(Backend, Backend.id == Model.backend_id)
        .where(
            and_(
                Backend.engine == BackendEngine.MESH,
                Backend.status == BackendStatus.HEALTHY,
                Model.modality == Modality.MESH_GENERATION,
            )
        )
        .order_by(Model.name, Backend.id)
    )
    out: Dict[str, List[int]] = {}
    for name, backend_id in result.all():
        ids = out.setdefault(name, [])
        if backend_id not in ids:
            ids.append(backend_id)
    return out


async def model_is_configured(db: AsyncSession, model_name: str) -> bool:
    """Is this model known to the fleet at all, regardless of backend health?

    ``get_backends_with_model`` filters on ``BackendStatus.HEALTHY``, so it
    answers "can I route to this right now" — not "does this model exist".
    Distinguishing the two is what lets the API return 503 (temporarily
    unavailable) instead of 404 (no such model) when every replica of a
    configured model is down at once.
    """
    query = (
        select(Model.id)
        .join(Backend, Model.backend_id == Backend.id)
        .where(
            and_(
                Model.name == model_name,
                # Mirror the routable-model filter: model-less engines serve no
                # inference, so a stale Model row there is not "configured".
                Backend.engine.notin_(MODELLESS_ENGINES),
            )
        )
        .limit(1)
    )
    result = await db.execute(query)
    return result.scalar_one_or_none() is not None


async def upsert_model(
    db: AsyncSession,
    backend_id: int,
    name: str,
    modality: Modality = Modality.CHAT,
    context_length: Optional[int] = None,
    supports_multimodal: bool = False,
    supports_thinking: bool = False,
    supports_tools: bool = False,
    supports_structured_output: bool = True,
    is_loaded: bool = False,
    quantization: Optional[str] = None,
    model_format: Optional[str] = None,
    capabilities_json: Optional[str] = None,
    embedding_length: Optional[int] = None,
    head_count: Optional[int] = None,
    layer_count: Optional[int] = None,
    feed_forward_length: Optional[int] = None,
    parent_model: Optional[str] = None,
    model_max_context: Optional[int] = None,
) -> Model:
    """Create or update a model record.

    Uses SELECT FOR UPDATE to prevent race conditions where concurrent
    discovery cycles could create duplicate rows for the same
    (backend_id, name) pair.
    """
    result = await db.execute(
        select(Model).where(
            and_(Model.backend_id == backend_id, Model.name == name)
        ).with_for_update()
    )
    model = result.scalar_one_or_none()

    # If admin has set an override, use it instead of auto-detected value.
    # Check BOTH this instance's override AND any sibling instance with the
    # same model name — model capabilities like multimodal are inherent to
    # the model itself, not the backend serving it.
    effective_multimodal = supports_multimodal
    effective_thinking = supports_thinking
    effective_tools = supports_tools

    if model:
        if model.multimodal_override is not None:
            effective_multimodal = model.multimodal_override
        if model.thinking_override is not None:
            effective_thinking = model.thinking_override
        if model.tools_override is not None:
            effective_tools = model.tools_override

    # Inherit overrides from sibling instances of the same model name
    # on other backends (model properties are model-level, not backend-level)
    if not (model and model.multimodal_override is not None):
        sibling_result = await db.execute(
            select(Model).where(
                and_(Model.name == name, Model.backend_id != backend_id)
            )
        )
        for sibling in sibling_result.scalars().all():
            if sibling.multimodal_override is not None:
                effective_multimodal = sibling.multimodal_override
                break
            if sibling.supports_multimodal and not effective_multimodal:
                effective_multimodal = True

    if model:
        # UPDATE existing model record
        # Preserve existing non-default modality if discovery passes the
        # default CHAT — prevents overwriting admin-set modalities like
        # IMAGE_GENERATION that discovery heuristics don't detect.
        if modality != Modality.CHAT or model.modality == Modality.CHAT:
            model.modality = modality
        # modality_override is admin-set only (migration 100); discovery never
        # touches it, and routing reads it ahead of `modality`.
        model.context_length = model.context_length_override if model.context_length_override is not None else (context_length if context_length is not None else model.context_length)
        model.model_max_context = model_max_context if model_max_context is not None else model.model_max_context
        model.supports_multimodal = effective_multimodal
        model.supports_thinking = effective_thinking
        model.supports_tools = effective_tools
        model.supports_structured_output = supports_structured_output
        model.is_loaded = is_loaded
        model.quantization = model.quantization_override if model.quantization_override is not None else quantization
        model.model_format = model.model_format_override if model.model_format_override is not None else model_format
        model.capabilities = model.capabilities_override if model.capabilities_override is not None else capabilities_json
        model.embedding_length = model.embedding_length_override if model.embedding_length_override is not None else embedding_length
        model.head_count = model.head_count_override if model.head_count_override is not None else head_count
        model.layer_count = model.layer_count_override if model.layer_count_override is not None else layer_count
        model.feed_forward_length = model.feed_forward_length_override if model.feed_forward_length_override is not None else feed_forward_length
        model.parent_model = model.parent_model_override if model.parent_model_override is not None else parent_model
        model.family = model.family_override if model.family_override is not None else model.family
        model.parameter_count = model.parameter_count_override if model.parameter_count_override is not None else model.parameter_count
    else:
        # INSERT new model record. A new replica takes the model's
        # reasoning-history override from its siblings (the admin toggle sets
        # every row of the name), so every backend serving it decides alike.
        sibling_rh = await db.execute(
            select(Model.reasoning_history_override).where(
                and_(
                    Model.name == name,
                    Model.backend_id != backend_id,
                    Model.reasoning_history_override.is_not(None),
                )
            ).limit(1)
        )
        model = Model(
            backend_id=backend_id,
            name=name,
            modality=modality,
            reasoning_history_override=sibling_rh.scalar_one_or_none(),
            context_length=context_length,
            model_max_context=model_max_context,
            supports_multimodal=effective_multimodal,
            supports_thinking=effective_thinking,
            supports_tools=effective_tools,
            supports_structured_output=supports_structured_output,
            is_loaded=is_loaded,
            quantization=quantization,
            model_format=model_format,
            capabilities=capabilities_json,
            embedding_length=embedding_length,
            head_count=head_count,
            layer_count=layer_count,
            feed_forward_length=feed_forward_length,
            parent_model=parent_model,
        )
        db.add(model)

    try:
        await db.flush()
    except Exception as exc:
        # Handle race condition: another thread inserted the same row
        # between our SELECT and INSERT. Roll back and retry as UPDATE.
        if "Duplicate entry" in str(exc) or "IntegrityError" in type(exc).__name__:
            await db.rollback()
            result = await db.execute(
                select(Model).where(
                    and_(Model.backend_id == backend_id, Model.name == name)
                ).with_for_update()
            )
            model = result.scalar_one_or_none()
            if model:
                model.context_length = context_length if context_length is not None else model.context_length
                model.is_loaded = is_loaded
                await db.flush()
                return model
        raise
    return model


async def get_model_by_id(db: AsyncSession, model_id: int) -> Optional[Model]:
    """Get a model by its ID."""
    result = await db.execute(select(Model).where(Model.id == model_id))
    return result.scalar_one_or_none()


async def set_model_multimodal_override(
    db: AsyncSession, model_id: int, value: Optional[bool]
) -> Optional[Model]:
    """Set the multimodal override for a model.

    When value is True/False, admin's choice sticks regardless of auto-detect.
    When value is None, auto-detection controls the value.

    Propagates to all instances of the same model name across all backends,
    since multimodal is a model-level property, not backend-level.
    """
    model = await get_model_by_id(db, model_id)
    if not model:
        return None
    # Propagate to all instances with the same name
    await set_multimodal_override_by_name(db, model.name, value)
    return model


async def get_all_models_with_backends(db: AsyncSession) -> list[Model]:
    """Get all models with their backend relationship eagerly loaded."""
    result = await db.execute(
        select(Model).options(selectinload(Model.backend)).order_by(Model.name)
    )
    return list(result.scalars().all())


async def get_models_grouped_by_name(db: AsyncSession) -> dict:
    """Get all models grouped by name, each with backend eagerly loaded."""
    result = await db.execute(
        select(Model).options(selectinload(Model.backend)).order_by(Model.name)
    )
    models = list(result.scalars().all())
    grouped: dict = {}
    for m in models:
        grouped.setdefault(m.name, []).append(m)
    return grouped


async def set_multimodal_override_by_name(
    db: AsyncSession, model_name: str, value: Optional[bool]
) -> int:
    """Set multimodal override for ALL model rows with the given name."""
    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        m.multimodal_override = value
        if value is not None:
            m.supports_multimodal = value
    await db.flush()
    return len(models)


async def set_pricing_by_name(
    db: AsyncSession,
    model_name: str,
    is_paid: bool,
    price_per_million_prompt: Optional[decimal.Decimal],
    price_per_million_completion: Optional[decimal.Decimal],
) -> int:
    """Set pricing for ALL model rows with the given name.

    Pricing is a property of the model NAME, not of a backend row (the same
    convention as the capability overrides): every replica of a model carries
    the same price, so the gate and the ledger never disagree about what a
    model costs. ``is_paid`` plus both prices decide billability
    (Model.is_billable); a model flagged paid with a missing price is not
    billable and behaves as free.
    """
    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        m.is_paid = is_paid
        m.price_per_million_prompt = price_per_million_prompt
        m.price_per_million_completion = price_per_million_completion
    await db.flush()
    return len(models)


async def set_thinking_override_by_name(
    db: AsyncSession, model_name: str, value: Optional[bool]
) -> int:
    """Set thinking override for ALL model rows with the given name."""
    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        m.thinking_override = value
        if value is not None:
            m.supports_thinking = value
    await db.flush()
    return len(models)


async def set_reasoning_history_override_by_name(
    db: AsyncSession, model_name: str, value: Optional[bool]
) -> int:
    """Set the reasoning-history override for ALL model rows with the given name.

    None returns the model to the fleet setting (reasoning.forward_history).
    """
    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        m.reasoning_history_override = value
    await db.flush()
    return len(models)


async def set_tools_override_by_name(
    db: AsyncSession, model_name: str, value: Optional[bool]
) -> int:
    """Set tools override for ALL model rows with the given name."""
    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        m.tools_override = value
        if value is not None:
            m.supports_tools = value
    await db.flush()
    return len(models)


async def update_model_overrides_by_name(
    db: AsyncSession, model_name: str, overrides: dict
) -> int:
    """Set metadata overrides for ALL model rows with the given name.

    Accepts a dict mapping override field names to values.
    A value of None clears the override (back to auto-detect).
    Also applies the effective value to the base field when setting an override.
    """
    # Map override field -> base field
    override_to_base = {
        "context_length_override": "context_length",
        "embedding_length_override": "embedding_length",
        "head_count_override": "head_count",
        "layer_count_override": "layer_count",
        "feed_forward_length_override": "feed_forward_length",
        "capabilities_override": "capabilities",
        "family_override": "family",
        "parameter_count_override": "parameter_count",
        "quantization_override": "quantization",
        "model_format_override": "model_format",
        "parent_model_override": "parent_model",
        "modality_override": "modality",
    }

    # Direct fields (admin-only, no auto-detect source)
    direct_fields = {"description", "model_url", "huggingface_url"}

    result = await db.execute(select(Model).where(Model.name == model_name))
    models = list(result.scalars().all())
    for m in models:
        for field, value in overrides.items():
            if field in direct_fields:
                if hasattr(m, field):
                    setattr(m, field, value)
            elif hasattr(m, field):
                setattr(m, field, value)
                # Also set the base field so the display value updates immediately
                base_field = override_to_base.get(field)
                if base_field and value is not None:
                    setattr(m, base_field, value)
    await db.flush()
    return len(models)


async def remove_stale_models(
    db: AsyncSession, backend_id: int, current_model_names: List[str]
) -> int:
    """Remove models for a backend that are no longer discovered."""
    if not current_model_names:
        return 0
    result = await db.execute(
        delete(Model).where(
            and_(
                Model.backend_id == backend_id,
                Model.name.notin_(current_model_names),
            )
        )
    )
    await db.flush()
    return result.rowcount


async def get_models_needing_enrichment(
    db: AsyncSession, limit: int = 3
) -> List[Model]:
    """Get one Model row per unique model name where description is NULL.

    Returns at most ``limit`` models, picking one representative row per
    distinct name so the enrichment loop does not process the same model
    name multiple times in a single batch.
    """
    # Subquery: one model id per distinct name where description IS NULL
    subq = (
        select(func.min(Model.id).label("mid"))
        .where(Model.description.is_(None))
        .group_by(Model.name)
        .limit(limit)
        .subquery()
    )
    result = await db.execute(
        select(Model).where(Model.id.in_(select(subq.c.mid)))
    )
    return list(result.scalars().all())


async def set_model_description_by_name(
    db: AsyncSession, model_name: str, description: str
) -> int:
    """Set description on ALL Model rows matching the given name."""
    result = await db.execute(
        update(Model)
        .where(Model.name == model_name)
        .values(description=description)
    )
    await db.flush()
    return result.rowcount


async def get_cached_description(db: AsyncSession, model_name: str) -> Optional[str]:
    """Look up a cached description for a model name."""
    result = await db.execute(
        select(ModelDescriptionCache.description)
        .where(ModelDescriptionCache.name == model_name)
    )
    row = result.scalar_one_or_none()
    return row


async def set_cached_description(db: AsyncSession, model_name: str, description: str) -> None:
    """Upsert a description into the model description cache."""
    result = await db.execute(
        select(ModelDescriptionCache).where(ModelDescriptionCache.name == model_name)
    )
    existing = result.scalar_one_or_none()
    if existing:
        existing.description = description
    else:
        db.add(ModelDescriptionCache(name=model_name, description=description))
    await db.flush()


async def get_all_available_models(db: AsyncSession) -> List[Tuple[str, List[Backend]]]:
    """Get all unique model names with their available backends."""
    result = await db.execute(
        select(Model.name, Backend)
        .join(Backend)
        .where(Backend.status == BackendStatus.HEALTHY)
        .order_by(Model.name)
    )
    # Group by model name
    models_dict: dict[str, List[Backend]] = {}
    for row in result.all():
        model_name, backend = row
        if model_name not in models_dict:
            models_dict[model_name] = []
        models_dict[model_name].append(backend)
    return list(models_dict.items())


# Request/Response CRUD
async def create_request(
    db: AsyncSession,
    user_id: int,
    api_key_id: int,
    endpoint: str,
    model: str,
    modality: Modality,
    is_streaming: bool = False,
    messages: Optional[dict] = None,
    prompt: Optional[str] = None,
    parameters: Optional[dict] = None,
    response_format: Optional[dict] = None,
    client_ip: Optional[str] = None,
    user_agent: Optional[str] = None,
) -> Request:
    """Create a new request record."""
    request = Request(
        user_id=user_id,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model=model,
        modality=modality,
        is_streaming=is_streaming,
        messages=messages,
        prompt=prompt,
        parameters=parameters,
        response_format=response_format,
        client_ip=client_ip,
        user_agent=user_agent,
        status=RequestStatus.QUEUED,
    )
    db.add(request)
    await db.flush()
    return request


async def update_request_started(
    db: AsyncSession, request_id: int, backend_id: int
) -> Optional[Request]:
    """Update request when processing starts."""
    result = await db.execute(select(Request).where(Request.id == request_id))
    request = result.scalar_one_or_none()
    if request:
        request.status = RequestStatus.PROCESSING
        request.backend_id = backend_id
        request.started_at = datetime.now(timezone.utc)
        queue_delay = request.started_at - _ensure_aware(request.queued_at)
        request.queue_delay_ms = int(queue_delay.total_seconds() * 1000)
        await db.flush()
    return request


async def update_request_completed(
    db: AsyncSession,
    request_id: int,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    tokens_estimated: bool = False,
    backend_id: Optional[int] = None,
) -> Optional[Request]:
    """Update request when completed."""
    result = await db.execute(select(Request).where(Request.id == request_id))
    request = result.scalar_one_or_none()
    if request:
        request.status = RequestStatus.COMPLETED
        request.completed_at = datetime.now(timezone.utc)
        if backend_id is not None:
            request.backend_id = backend_id
        if request.started_at:
            processing_time = request.completed_at - _ensure_aware(request.started_at)
            request.processing_time_ms = int(processing_time.total_seconds() * 1000)
        total_time = request.completed_at - _ensure_aware(request.queued_at)
        request.total_time_ms = int(total_time.total_seconds() * 1000)
        request.prompt_tokens = prompt_tokens
        request.completion_tokens = completion_tokens
        if prompt_tokens is not None or completion_tokens is not None:
            request.total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
        request.tokens_estimated = tokens_estimated
        await db.flush()
    return request


async def update_request_failed(
    db: AsyncSession, request_id: int, error_message: str, error_code: Optional[str] = None
) -> Optional[Request]:
    """Update request when failed."""
    result = await db.execute(select(Request).where(Request.id == request_id))
    request = result.scalar_one_or_none()
    if request:
        request.status = RequestStatus.FAILED
        request.completed_at = datetime.now(timezone.utc)
        request.error_message = error_message
        request.error_code = error_code
        if request.started_at:
            processing_time = request.completed_at - _ensure_aware(request.started_at)
            request.processing_time_ms = int(processing_time.total_seconds() * 1000)
        total_time = request.completed_at - _ensure_aware(request.queued_at)
        request.total_time_ms = int(total_time.total_seconds() * 1000)
        await db.flush()
    return request


async def create_response(
    db: AsyncSession,
    request_id: int,
    content: Optional[str] = None,
    finish_reason: Optional[str] = None,
    chunk_count: int = 0,
    first_token_time_ms: Optional[int] = None,
    structured_output_valid: Optional[bool] = None,
    validation_errors: Optional[list] = None,
    raw_response: Optional[dict] = None,
) -> Response:
    """Create a response record."""
    response = Response(
        request_id=request_id,
        content=content,
        finish_reason=finish_reason,
        chunk_count=chunk_count,
        first_token_time_ms=first_token_time_ms,
        structured_output_valid=structured_output_valid,
        validation_errors=validation_errors,
        raw_response=raw_response,
    )
    db.add(response)
    await db.flush()
    return response


async def get_user_usage_in_window(
    db: AsyncSession, user_id: int, window_seconds: int
) -> int:
    """Get total tokens used by user in a time window."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
    result = await db.execute(
        select(func.coalesce(func.sum(Request.total_tokens), 0))
        .where(
            and_(
                Request.user_id == user_id,
                Request.created_at >= cutoff,
                Request.total_tokens.isnot(None),
            )
        )
    )
    return result.scalar_one() or 0


# Telemetry CRUD
async def create_telemetry_snapshot(
    db: AsyncSession,
    backend_id: int,
    gpu_utilization: Optional[float] = None,
    gpu_memory_used_gb: Optional[float] = None,
    gpu_memory_total_gb: Optional[float] = None,
    active_requests: int = 0,
    queued_requests: int = 0,
    loaded_models: Optional[list] = None,
    gpu_power_draw_watts: Optional[float] = None,
    gpu_fan_speed_percent: Optional[float] = None,
    gpu_temperature: Optional[float] = None,
) -> BackendTelemetry:
    """Create a telemetry snapshot."""
    telemetry = BackendTelemetry(
        backend_id=backend_id,
        gpu_utilization=gpu_utilization,
        gpu_memory_used_gb=gpu_memory_used_gb,
        gpu_memory_total_gb=gpu_memory_total_gb,
        gpu_temperature=gpu_temperature,
        gpu_power_draw_watts=gpu_power_draw_watts,
        gpu_fan_speed_percent=gpu_fan_speed_percent,
        active_requests=active_requests,
        queued_requests=queued_requests,
        loaded_models=loaded_models,
    )
    db.add(telemetry)
    await db.flush()
    return telemetry


async def get_latest_telemetry(
    db: AsyncSession, backend_id: int
) -> Optional[BackendTelemetry]:
    """Get latest telemetry snapshot for a backend."""
    result = await db.execute(
        select(BackendTelemetry)
        .where(BackendTelemetry.backend_id == backend_id)
        .order_by(BackendTelemetry.timestamp.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


# GPU Device CRUD
async def upsert_gpu_device(
    db: AsyncSession,
    node_id: int,
    gpu_index: int,
    uuid: Optional[str] = None,
    name: Optional[str] = None,
    pci_bus_id: Optional[str] = None,
    compute_capability: Optional[str] = None,
    memory_total_gb: Optional[float] = None,
    power_limit_watts: Optional[float] = None,
) -> GPUDevice:
    """Create or update a GPU device record."""
    result = await db.execute(
        select(GPUDevice).where(
            and_(GPUDevice.node_id == node_id, GPUDevice.gpu_index == gpu_index)
        )
    )
    device = result.scalar_one_or_none()

    if device:
        if uuid is not None:
            device.uuid = uuid
        if name is not None:
            device.name = name
        if pci_bus_id is not None:
            device.pci_bus_id = pci_bus_id
        if compute_capability is not None:
            device.compute_capability = compute_capability
        if memory_total_gb is not None:
            device.memory_total_gb = memory_total_gb
        if power_limit_watts is not None:
            device.power_limit_watts = power_limit_watts
    else:
        device = GPUDevice(
            node_id=node_id,
            gpu_index=gpu_index,
            uuid=uuid,
            name=name,
            pci_bus_id=pci_bus_id,
            compute_capability=compute_capability,
            memory_total_gb=memory_total_gb,
            power_limit_watts=power_limit_watts,
        )
        db.add(device)

    await db.flush()
    return device


async def create_gpu_device_telemetry(
    db: AsyncSession,
    gpu_device_id: int,
    utilization_gpu: Optional[float] = None,
    utilization_memory: Optional[float] = None,
    memory_used_gb: Optional[float] = None,
    memory_free_gb: Optional[float] = None,
    temperature_gpu: Optional[float] = None,
    temperature_memory: Optional[float] = None,
    power_draw_watts: Optional[float] = None,
    fan_speed_percent: Optional[float] = None,
    clock_sm_mhz: Optional[int] = None,
    clock_memory_mhz: Optional[int] = None,
) -> GPUDeviceTelemetry:
    """Create a per-GPU telemetry snapshot."""
    telemetry = GPUDeviceTelemetry(
        gpu_device_id=gpu_device_id,
        utilization_gpu=utilization_gpu,
        utilization_memory=utilization_memory,
        memory_used_gb=memory_used_gb,
        memory_free_gb=memory_free_gb,
        temperature_gpu=temperature_gpu,
        temperature_memory=temperature_memory,
        power_draw_watts=power_draw_watts,
        fan_speed_percent=fan_speed_percent,
        clock_sm_mhz=clock_sm_mhz,
        clock_memory_mhz=clock_memory_mhz,
    )
    db.add(telemetry)
    await db.flush()
    return telemetry


async def get_gpu_devices_for_node(
    db: AsyncSession, node_id: int
) -> List[GPUDevice]:
    """Get all GPU devices for a node."""
    result = await db.execute(
        select(GPUDevice)
        .where(GPUDevice.node_id == node_id)
        .order_by(GPUDevice.gpu_index)
    )
    return list(result.scalars().all())


async def get_gpu_devices_for_backend(
    db: AsyncSession, backend_id: int
) -> List[GPUDevice]:
    """Get GPU devices assigned to a backend (via its node + gpu_indices)."""
    # Look up the backend's node_id and gpu_indices
    result = await db.execute(
        select(Backend.node_id, Backend.gpu_indices).where(Backend.id == backend_id)
    )
    row = result.one_or_none()
    if not row or not row[0]:
        return []

    node_id, gpu_indices = row

    query = (
        select(GPUDevice)
        .where(GPUDevice.node_id == node_id)
        .order_by(GPUDevice.gpu_index)
    )
    if gpu_indices:
        query = query.where(GPUDevice.gpu_index.in_(gpu_indices))

    result = await db.execute(query)
    return list(result.scalars().all())


async def get_all_gpu_devices(db: AsyncSession) -> List[GPUDevice]:
    """Get all GPU devices across all nodes."""
    result = await db.execute(
        select(GPUDevice).order_by(GPUDevice.node_id, GPUDevice.gpu_index)
    )
    return list(result.scalars().all())


async def get_backend_telemetry_history(
    db: AsyncSession,
    backend_id: int,
    start: datetime,
    end: datetime,
    resolution_minutes: int = 5,
) -> List[dict]:
    """Get aggregated backend telemetry history with time bucketing."""
    from sqlalchemy import text

    query = text("""
        SELECT
            DATE_FORMAT(timestamp, :bucket_format) as time_bucket,
            AVG(gpu_utilization) as avg_gpu_utilization,
            MIN(gpu_utilization) as min_gpu_utilization,
            MAX(gpu_utilization) as max_gpu_utilization,
            AVG(gpu_memory_used_gb) as avg_gpu_memory_used_gb,
            AVG(gpu_memory_total_gb) as avg_gpu_memory_total_gb,
            AVG(gpu_temperature) as avg_gpu_temperature,
            AVG(gpu_power_draw_watts) as avg_gpu_power_draw_watts,
            AVG(active_requests) as avg_active_requests,
            AVG(queued_requests) as avg_queued_requests,
            AVG(requests_per_second) as avg_requests_per_second
        FROM backend_telemetry
        WHERE backend_id = :backend_id
          AND timestamp >= :start
          AND timestamp <= :end
        GROUP BY time_bucket
        ORDER BY time_bucket
    """)

    # Choose bucket format based on resolution
    if resolution_minutes <= 1:
        bucket_format = "%Y-%m-%d %H:%i"
    elif resolution_minutes <= 5:
        # Round to 5-minute intervals
        bucket_format = "%Y-%m-%d %H:"
        # Use a more complex expression for 5-min bucketing
        query = text("""
            SELECT
                CONCAT(DATE_FORMAT(timestamp, '%Y-%m-%d %H:'),
                       LPAD(FLOOR(MINUTE(timestamp) / :res_min) * :res_min, 2, '0')) as time_bucket,
                AVG(gpu_utilization) as avg_gpu_utilization,
                MIN(gpu_utilization) as min_gpu_utilization,
                MAX(gpu_utilization) as max_gpu_utilization,
                AVG(gpu_memory_used_gb) as avg_gpu_memory_used_gb,
                AVG(gpu_memory_total_gb) as avg_gpu_memory_total_gb,
                AVG(gpu_temperature) as avg_gpu_temperature,
                AVG(gpu_power_draw_watts) as avg_gpu_power_draw_watts,
                AVG(active_requests) as avg_active_requests,
                AVG(queued_requests) as avg_queued_requests,
                AVG(requests_per_second) as avg_requests_per_second
            FROM backend_telemetry
            WHERE backend_id = :backend_id
              AND timestamp >= :start
              AND timestamp <= :end
            GROUP BY time_bucket
            ORDER BY time_bucket
        """)
    elif resolution_minutes <= 60:
        bucket_format = "%Y-%m-%d %H:00"
    else:
        bucket_format = "%Y-%m-%d"

    params = {
        "backend_id": backend_id,
        "start": start,
        "end": end,
        "bucket_format": bucket_format,
        "res_min": resolution_minutes,
    }

    result = await db.execute(query, params)
    rows = result.mappings().all()

    return [
        {
            "timestamp": row["time_bucket"],
            "gpu_utilization": row["avg_gpu_utilization"],
            "gpu_utilization_min": row["min_gpu_utilization"],
            "gpu_utilization_max": row["max_gpu_utilization"],
            "gpu_memory_used_gb": row["avg_gpu_memory_used_gb"],
            "gpu_memory_total_gb": row["avg_gpu_memory_total_gb"],
            "gpu_temperature": row["avg_gpu_temperature"],
            "gpu_power_draw_watts": row["avg_gpu_power_draw_watts"],
            "active_requests": row["avg_active_requests"],
            "queued_requests": row["avg_queued_requests"],
            "requests_per_second": row["avg_requests_per_second"],
        }
        for row in rows
    ]


async def get_gpu_device_telemetry_history(
    db: AsyncSession,
    gpu_device_id: int,
    start: datetime,
    end: datetime,
    resolution_minutes: int = 5,
) -> List[dict]:
    """Get aggregated per-GPU telemetry history with time bucketing."""
    from sqlalchemy import text

    query = text("""
        SELECT
            CONCAT(DATE_FORMAT(timestamp, '%Y-%m-%d %H:'),
                   LPAD(FLOOR(MINUTE(timestamp) / :res_min) * :res_min, 2, '0')) as time_bucket,
            AVG(utilization_gpu) as avg_utilization_gpu,
            MIN(utilization_gpu) as min_utilization_gpu,
            MAX(utilization_gpu) as max_utilization_gpu,
            AVG(utilization_memory) as avg_utilization_memory,
            AVG(memory_used_gb) as avg_memory_used_gb,
            AVG(memory_free_gb) as avg_memory_free_gb,
            AVG(temperature_gpu) as avg_temperature_gpu,
            AVG(temperature_memory) as avg_temperature_memory,
            AVG(power_draw_watts) as avg_power_draw_watts,
            AVG(fan_speed_percent) as avg_fan_speed_percent,
            AVG(clock_sm_mhz) as avg_clock_sm_mhz,
            AVG(clock_memory_mhz) as avg_clock_memory_mhz
        FROM gpu_device_telemetry
        WHERE gpu_device_id = :gpu_device_id
          AND timestamp >= :start
          AND timestamp <= :end
        GROUP BY time_bucket
        ORDER BY time_bucket
    """)

    result = await db.execute(query, {
        "gpu_device_id": gpu_device_id,
        "start": start,
        "end": end,
        "res_min": resolution_minutes,
    })
    rows = result.mappings().all()

    return [
        {
            "timestamp": row["time_bucket"],
            "utilization_gpu": row["avg_utilization_gpu"],
            "utilization_gpu_min": row["min_utilization_gpu"],
            "utilization_gpu_max": row["max_utilization_gpu"],
            "utilization_memory": row["avg_utilization_memory"],
            "memory_used_gb": row["avg_memory_used_gb"],
            "memory_free_gb": row["avg_memory_free_gb"],
            "temperature_gpu": row["avg_temperature_gpu"],
            "temperature_memory": row["avg_temperature_memory"],
            "power_draw_watts": row["avg_power_draw_watts"],
            "fan_speed_percent": row["avg_fan_speed_percent"],
            "clock_sm_mhz": row["avg_clock_sm_mhz"],
            "clock_memory_mhz": row["avg_clock_memory_mhz"],
        }
        for row in rows
    ]


async def get_latest_gpu_device_telemetry(
    db: AsyncSession, node_id: int
) -> List[GPUDeviceTelemetry]:
    """Get the most recent telemetry for each GPU device on a node."""
    # Get device IDs for this node
    device_result = await db.execute(
        select(GPUDevice.id).where(GPUDevice.node_id == node_id)
    )
    device_ids = [row[0] for row in device_result.all()]

    if not device_ids:
        return []

    # Max timestamp per device via a pure-ORM grouped aggregate — no raw
    # string SQL; .in_() emits a fully bound IN() list.
    result = await db.execute(
        select(
            GPUDeviceTelemetry.gpu_device_id,
            func.max(GPUDeviceTelemetry.timestamp).label("max_ts"),
        )
        .where(GPUDeviceTelemetry.gpu_device_id.in_(device_ids))
        .group_by(GPUDeviceTelemetry.gpu_device_id)
    )
    latest_map = {row[0]: row[1] for row in result.all()}

    if not latest_map:
        return []

    # Fetch the actual rows
    conditions = []
    for device_id, max_ts in latest_map.items():
        conditions.append(
            and_(
                GPUDeviceTelemetry.gpu_device_id == device_id,
                GPUDeviceTelemetry.timestamp == max_ts,
            )
        )

    result = await db.execute(
        select(GPUDeviceTelemetry).where(or_(*conditions))
    )
    return list(result.scalars().all())




async def create_node_telemetry(
    db: AsyncSession,
    node_id: int,
    server_power_watts: Optional[int] = None,
    gpu_power_watts: Optional[float] = None,
) -> NodeTelemetry:
    """Insert a node-level telemetry snapshot (server + GPU power)."""
    entry = NodeTelemetry(
        node_id=node_id,
        server_power_watts=server_power_watts,
        gpu_power_watts=gpu_power_watts,
    )
    db.add(entry)
    await db.flush()
    return entry


async def get_node_telemetry_history(
    db: AsyncSession,
    node_id: int,
    start: datetime,
    end: datetime,
    resolution_minutes: int = 5,
) -> List[dict]:
    """Get aggregated node telemetry history with time bucketing."""
    from sqlalchemy import text

    query = text("""
        SELECT
            CONCAT(DATE_FORMAT(timestamp, '%Y-%m-%d %H:'),
                   LPAD(FLOOR(MINUTE(timestamp) / :res_min) * :res_min, 2, '0')) as time_bucket,
            AVG(server_power_watts) as avg_server_power_watts,
            MIN(server_power_watts) as min_server_power_watts,
            MAX(server_power_watts) as max_server_power_watts,
            AVG(gpu_power_watts) as avg_gpu_power_watts,
            MIN(gpu_power_watts) as min_gpu_power_watts,
            MAX(gpu_power_watts) as max_gpu_power_watts
        FROM node_telemetry
        WHERE node_id = :node_id
          AND timestamp >= :start
          AND timestamp <= :end
        GROUP BY time_bucket
        ORDER BY time_bucket
    """)

    result = await db.execute(query, {
        "node_id": node_id,
        "start": start,
        "end": end,
        "res_min": resolution_minutes,
    })
    rows = result.mappings().all()

    return [
        {
            "timestamp": row["time_bucket"],
            "server_power_watts": row["avg_server_power_watts"],
            "server_power_watts_min": row["min_server_power_watts"],
            "server_power_watts_max": row["max_server_power_watts"],
            "gpu_power_watts": row["avg_gpu_power_watts"],
            "gpu_power_watts_min": row["min_gpu_power_watts"],
            "gpu_power_watts_max": row["max_gpu_power_watts"],
        }
        for row in rows
    ]


async def get_cluster_power_history(
    db: AsyncSession,
    start: datetime,
    end: datetime,
    resolution_minutes: int = 5,
) -> List[dict]:
    """Get aggregated cluster-wide power history (all nodes summed)."""
    from sqlalchemy import text

    query = text("""
        SELECT
            time_bucket,
            SUM(avg_server_power) as total_server_power_watts,
            SUM(avg_gpu_power) as total_gpu_power_watts,
            COUNT(*) as node_count
        FROM (
            SELECT
                CONCAT(DATE_FORMAT(timestamp, '%Y-%m-%d %H:'),
                       LPAD(FLOOR(MINUTE(timestamp) / :res_min) * :res_min, 2, '0')) as time_bucket,
                node_id,
                AVG(server_power_watts) as avg_server_power,
                AVG(gpu_power_watts) as avg_gpu_power
            FROM node_telemetry
            WHERE timestamp >= :start
              AND timestamp <= :end
            GROUP BY time_bucket, node_id
        ) per_node
        GROUP BY time_bucket
        ORDER BY time_bucket
    """)

    result = await db.execute(query, {
        "start": start,
        "end": end,
        "res_min": resolution_minutes,
    })
    rows = result.mappings().all()

    return [
        {
            "timestamp": row["time_bucket"],
            "total_server_power_watts": row["total_server_power_watts"],
            "total_gpu_power_watts": row["total_gpu_power_watts"],
            "node_count": row["node_count"],
        }
        for row in rows
    ]



async def delete_expired_api_keys(
    db: AsyncSession, grace_days: int = 15
) -> int:
    """Delete API keys that have been expired for more than grace_days AND
    are referenced by nothing.

    Service keys are excluded — they never expire and are admin-managed.

    Several tables (requests, video jobs/assets, telemetry, …) carry an FK to
    api_keys.id with no ON DELETE action, so the old unconditional DELETE
    raised MariaDB 1451 on the first key that had ever been used — every run,
    for months — and nothing was ever pruned.  Every referencing FK is
    discovered from the metadata and excluded with NOT EXISTS, so a key with
    history stays (as ``expired``, see expire_overdue_api_keys) and only
    never-used keys are removed.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=grace_days)
    stmt = delete(ApiKey).where(
        ApiKey.is_service.is_(False),
        ApiKey.expires_at.isnot(None),
        ApiKey.expires_at < cutoff,
        ApiKey.status.in_([ApiKeyStatus.ACTIVE, ApiKeyStatus.EXPIRED]),
    )
    for column in _columns_referencing(ApiKey.__table__):
        stmt = stmt.where(~exists().where(column == ApiKey.id))
    result = await db.execute(stmt.execution_options(synchronize_session=False))
    await db.flush()
    return result.rowcount or 0


def _columns_referencing(table):
    """Every column in the schema whose FK points at ``table`` — derived from
    the metadata so a new referencing table can't silently re-break the prune."""
    from backend.app.db.models import Base

    cols = []
    for t in Base.metadata.tables.values():
        for c in t.columns:
            for fk in c.foreign_keys:
                if fk.column.table is table:
                    cols.append(c)
    return cols


async def count_user_active_api_keys(db: AsyncSession, user_id: int) -> int:
    """Count a user's own active API keys.

    This backs the group's max_api_keys allowance, so app-minted keys are
    excluded: a user should not lose the ability to create their own key
    because an application provisioned some on their behalf.
    """
    result = await db.execute(
        select(func.count(ApiKey.id)).where(
            ApiKey.user_id == user_id,
            ApiKey.status == ApiKeyStatus.ACTIVE,
            ApiKey.hidden.is_(False),
        )
    )
    return result.scalar() or 0


# Quota Request CRUD
async def create_quota_request(
    db: AsyncSession,
    request_type: str,
    justification: str,
    user_id: Optional[int] = None,
    requester_name: Optional[str] = None,
    requester_email: Optional[str] = None,
    affiliation: Optional[str] = None,
    requested_tokens: Optional[int] = None,
    requested_rpm: Optional[int] = None,
) -> QuotaRequest:
    """Create a quota or API key request."""
    quota_request = QuotaRequest(
        user_id=user_id,
        requester_name=requester_name,
        requester_email=requester_email,
        affiliation=affiliation,
        request_type=request_type,
        justification=justification,
        requested_tokens=requested_tokens,
        requested_rpm=requested_rpm,
        status=QuotaRequestStatus.PENDING,
    )
    db.add(quota_request)
    await db.flush()
    return quota_request


async def get_pending_quota_requests(db: AsyncSession) -> List[QuotaRequest]:
    """Get all pending quota requests."""
    result = await db.execute(
        select(QuotaRequest)
        .options(selectinload(QuotaRequest.user).selectinload(User.group))
        .where(QuotaRequest.status == QuotaRequestStatus.PENDING)
        .order_by(QuotaRequest.created_at.asc())
    )
    return list(result.scalars().all())


async def review_quota_request(
    db: AsyncSession,
    request_id: int,
    reviewer_id: int,
    status: QuotaRequestStatus,
    review_notes: Optional[str] = None,
    granted_tokens: Optional[int] = None,
) -> Optional[QuotaRequest]:
    """Review a quota request, APPLYING the grant in the same transaction.

    Before this applied anything, approving a request only set review metadata
    and the granted amount was written to the audit log and dropped — the user
    could spend exactly as much afterwards as before (GitHub issue #11). The
    grant is now written to ``quotas.token_budget_override`` here, so a caller
    cannot record an approval without also applying it.

    ``granted_tokens`` semantics:
      * ``None`` on an approval -> grant the amount the user asked for. An
        admin approving without naming a figure plainly means "yes, that".
      * ``n``    -> grant exactly n (overrides the request).
      * ignored entirely on a denial.

    Replacement, not addition: the override becomes the user's budget. Two
    approvals of the same request therefore leave the same state as one, and an
    admin reading "budget = 250000" sees what the user actually gets.
    """
    result = await db.execute(
        select(QuotaRequest).where(QuotaRequest.id == request_id)
    )
    quota_request = result.scalar_one_or_none()
    if not quota_request:
        return None

    # Validate BEFORE touching any row. get_async_db() commits on normal
    # request completion, and the dashboard path turns a ValueError into a
    # redirect (a normal completion) — so if the status were already set to
    # APPROVED here, a rejected amount would commit an approval with no grant
    # applied: the very bug this function exists to fix.
    amount: Optional[int] = None
    if status == QuotaRequestStatus.APPROVED:
        amount = granted_tokens if granted_tokens is not None else quota_request.requested_tokens
        # Negative is meaningless. 0 IS allowed and means unlimited — the same
        # semantics groups.token_budget has always had, and what the admin form
        # says it means.
        if amount is None or int(amount) < 0:
            raise ValueError("granted_tokens must be zero or positive")

    quota_request.status = status
    quota_request.reviewed_by = reviewer_id
    quota_request.reviewed_at = datetime.now(timezone.utc)
    quota_request.review_notes = review_notes

    if status == QuotaRequestStatus.APPROVED:
        quota = await get_user_quota(db, quota_request.user_id)
        if quota is None:
            # No quota row yet. Create one rather than dropping the grant —
            # losing it silently is the bug this function exists to fix. RPM
            # comes from the user's group, matching every other creation site.
            _u = await get_user_by_id(db, quota_request.user_id)
            _rpm = _u.group.rpm_limit if (_u and _u.group) else 30
            quota = await create_quota(db, user_id=quota_request.user_id, rpm_limit=_rpm)
        quota.token_budget_override = int(amount)

    await db.flush()
    return quota_request


# Service Key Request CRUD
async def create_service_key_request(
    db: AsyncSession,
    api_key_id: int,
    user_id: int,
    service_name: str,
    reason: str,
    alternative_contacts: Optional[str] = None,
    data_risk_level: str = "low",
    compliance_tags: Optional[str] = None,
    compliance_other: Optional[str] = None,
) -> ServiceKeyRequest:
    """Create a service key promotion request."""
    req = ServiceKeyRequest(
        api_key_id=api_key_id,
        user_id=user_id,
        service_name=service_name,
        reason=reason,
        alternative_contacts=alternative_contacts,
        data_risk_level=data_risk_level,
        compliance_tags=compliance_tags,
        compliance_other=compliance_other,
        status=ServiceKeyRequestStatus.PENDING,
    )
    db.add(req)
    await db.flush()
    return req


async def get_pending_service_key_requests(db: AsyncSession) -> List[ServiceKeyRequest]:
    """Get all pending service key requests with eager-loaded relations."""
    result = await db.execute(
        select(ServiceKeyRequest)
        .where(ServiceKeyRequest.status == ServiceKeyRequestStatus.PENDING)
        .options(
            selectinload(ServiceKeyRequest.api_key),
            selectinload(ServiceKeyRequest.user).selectinload(User.group),
        )
        .order_by(ServiceKeyRequest.created_at.asc())
    )
    return list(result.scalars().all())


async def get_user_service_key_requests(db: AsyncSession, user_id: int) -> List[ServiceKeyRequest]:
    """Get all service key requests for a user."""
    result = await db.execute(
        select(ServiceKeyRequest)
        .where(ServiceKeyRequest.user_id == user_id)
        .options(selectinload(ServiceKeyRequest.api_key))
        .order_by(ServiceKeyRequest.created_at.desc())
    )
    return list(result.scalars().all())


async def review_service_key_request(
    db: AsyncSession,
    request_id: int,
    reviewer_id: int,
    approved: bool,
    review_notes: Optional[str] = None,
    allow_ghost_creation: bool = False,
) -> Optional[ServiceKeyRequest]:
    """Approve or deny a service key request.

    If approved, promotes the associated API key to service status and sets the
    ghost-creation toggle — the whole forwarded-user attribution switch for the
    key (on: the email header is read and the request attributed to that user;
    off: the header is ignored and the request lands on the key's owner).
    """
    result = await db.execute(
        select(ServiceKeyRequest)
        .where(ServiceKeyRequest.id == request_id)
        .options(selectinload(ServiceKeyRequest.api_key))
    )
    req = result.scalar_one_or_none()
    if not req:
        return None

    req.status = ServiceKeyRequestStatus.APPROVED if approved else ServiceKeyRequestStatus.DENIED
    req.reviewed_by = reviewer_id
    req.reviewed_at = datetime.now(timezone.utc)
    req.review_notes = review_notes

    if approved and req.api_key:
        key = req.api_key
        key.is_service = True
        key.service_name = req.service_name
        key.service_contacts = req.alternative_contacts
        key.data_risk_level = req.data_risk_level
        key.compliance_tags = req.compliance_tags
        key.promoted_at = datetime.now(timezone.utc)
        key.promoted_by = reviewer_id
        key.expires_at = None  # Service keys never expire
        # Ghost-creation toggle: the attribution switch for this service key.
        key.allow_ghost_creation = bool(allow_ghost_creation)

    await db.flush()
    return req


async def request_service_key_revocation(
    db: AsyncSession,
    api_key_id: int,
    reason: str,
) -> Optional[ApiKey]:
    """User requests revocation of a service key (admin must execute)."""
    result = await db.execute(
        select(ApiKey).where(ApiKey.id == api_key_id, ApiKey.is_service.is_(True))
    )
    key = result.scalar_one_or_none()
    if key:
        key.revocation_requested_at = datetime.now(timezone.utc)
        key.revocation_reason = reason
        await db.flush()
    return key


async def revoke_service_key(db: AsyncSession, api_key_id: int) -> Optional[ApiKey]:
    """Admin revokes a service key."""
    result = await db.execute(
        select(ApiKey).where(ApiKey.id == api_key_id, ApiKey.is_service.is_(True))
    )
    key = result.scalar_one_or_none()
    if key:
        key.status = ApiKeyStatus.REVOKED
        await db.flush()
    return key


async def count_pending_service_key_requests(db: AsyncSession) -> int:
    """Count pending service key requests (for sidebar badge)."""
    result = await db.execute(
        select(func.count(ServiceKeyRequest.id)).where(
            ServiceKeyRequest.status == ServiceKeyRequestStatus.PENDING
        )
    )
    return result.scalar() or 0


# --- Paid-key requests (migration 096) ------------------------------------


async def create_paid_key_request(
    db: AsyncSession,
    api_key_id: int,
    user_id: int,
    billing_account_code: str,
    notes: Optional[str] = None,
) -> PaidKeyRequest:
    """Create a paid-key request for a designated key."""
    req = PaidKeyRequest(
        api_key_id=api_key_id,
        user_id=user_id,
        billing_account_code=billing_account_code,
        notes=notes,
        status=PaidKeyRequestStatus.PENDING,
    )
    db.add(req)
    await db.flush()
    return req


async def get_pending_paid_key_requests(db: AsyncSession) -> List[PaidKeyRequest]:
    """Get all pending paid-key requests with eager-loaded relations."""
    result = await db.execute(
        select(PaidKeyRequest)
        .where(PaidKeyRequest.status == PaidKeyRequestStatus.PENDING)
        .options(
            selectinload(PaidKeyRequest.api_key),
            selectinload(PaidKeyRequest.user).selectinload(User.group),
        )
        .order_by(PaidKeyRequest.created_at.asc())
    )
    return list(result.scalars().all())


async def get_user_paid_key_requests(db: AsyncSession, user_id: int) -> List[PaidKeyRequest]:
    """Get all paid-key requests for a user."""
    result = await db.execute(
        select(PaidKeyRequest)
        .where(PaidKeyRequest.user_id == user_id)
        .options(selectinload(PaidKeyRequest.api_key))
        .order_by(PaidKeyRequest.created_at.desc())
    )
    return list(result.scalars().all())


async def review_paid_key_request(
    db: AsyncSession,
    request_id: int,
    reviewer_id: int,
    approved: bool,
    review_notes: Optional[str] = None,
) -> Optional[PaidKeyRequest]:
    """Approve or deny a paid-key request.

    If approved, marks the designated API key as paid and records the billing
    account code, in the same transaction — the inference gate reads the
    entitlement from the key alone, with no join to this table.
    """
    result = await db.execute(
        select(PaidKeyRequest)
        .where(PaidKeyRequest.id == request_id)
        .options(selectinload(PaidKeyRequest.api_key))
    )
    req = result.scalar_one_or_none()
    if not req:
        return None

    req.status = PaidKeyRequestStatus.APPROVED if approved else PaidKeyRequestStatus.DENIED
    req.reviewed_by = reviewer_id
    req.reviewed_at = datetime.now(timezone.utc)
    req.review_notes = review_notes

    if approved and req.api_key:
        req.api_key.is_paid = True
        req.api_key.billing_account_code = req.billing_account_code

    await db.flush()
    return req


async def count_pending_paid_key_requests(db: AsyncSession) -> int:
    """Count pending paid-key requests (for sidebar badge)."""
    result = await db.execute(
        select(func.count(PaidKeyRequest.id)).where(
            PaidKeyRequest.status == PaidKeyRequestStatus.PENDING
        )
    )
    return result.scalar() or 0


# --- Paid-usage ledger (migration 097) ------------------------------------


def compute_paid_cost(
    prompt_tokens: int,
    completion_tokens: int,
    price_per_million_prompt,
    price_per_million_completion,
) -> decimal.Decimal:
    """USD cost of one paid completion from the price snapshot.

    cost = prompt/1e6 * prompt_price + completion/1e6 * completion_price.
    Quantized to 6 decimal places (the column's scale) with ROUND_HALF_UP so
    the stored cost matches what a finance reader would compute by hand.
    """
    prompt_cost = decimal.Decimal(prompt_tokens) / decimal.Decimal(1_000_000) * decimal.Decimal(price_per_million_prompt)
    completion_cost = decimal.Decimal(completion_tokens) / decimal.Decimal(1_000_000) * decimal.Decimal(price_per_million_completion)
    return (prompt_cost + completion_cost).quantize(
        decimal.Decimal("0.000001"), rounding=decimal.ROUND_HALF_UP
    )


async def record_paid_usage(
    db: AsyncSession,
    *,
    user_id: int,
    api_key_id: int,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    price_per_million_prompt,
    price_per_million_completion,
    request_uuid: str,
) -> PaidUsage:
    """Write one paid-usage ledger row. Idempotent on request_uuid.

    The completion path retries (deadlock retries, worker restarts); a retry
    must not bill twice. An existing row for the same request_uuid is returned
    unchanged rather than inserted again.
    """
    existing = await db.execute(
        select(PaidUsage).where(PaidUsage.request_uuid == request_uuid)
    )
    existing_row = existing.scalar_one_or_none()
    if existing_row is not None:
        return existing_row

    cost = compute_paid_cost(
        prompt_tokens, completion_tokens,
        price_per_million_prompt, price_per_million_completion,
    )
    row = PaidUsage(
        user_id=user_id,
        api_key_id=api_key_id,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        price_per_million_prompt=price_per_million_prompt,
        price_per_million_completion=price_per_million_completion,
        cost_usd=cost,
        request_uuid=request_uuid,
    )
    db.add(row)
    await db.flush()
    return row


async def get_paid_usage_for_period(
    db: AsyncSession,
    period_start: datetime,
    period_end: datetime,
) -> List[dict]:
    """Aggregate paid usage for the billing report, grouped by user and model.

    Returns one dict per (user, model) with token sums, request count, and the
    summed cost — the ledger already stores cost per row, so the report sums
    what was billed rather than recomputing from current prices. ``user_id``
    is None for a deleted account, whose ``billed_to`` names the person.
    """
    result = await db.execute(
        select(
            PaidUsage.user_id,
            PaidUsage.billed_to,
            PaidUsage.model,
            func.sum(PaidUsage.prompt_tokens).label("prompt_tokens"),
            func.sum(PaidUsage.completion_tokens).label("completion_tokens"),
            func.sum(PaidUsage.total_tokens).label("total_tokens"),
            func.sum(PaidUsage.cost_usd).label("cost_usd"),
            func.count(PaidUsage.id).label("request_count"),
        )
        .where(PaidUsage.created_at >= period_start)
        .where(PaidUsage.created_at < period_end)
        .group_by(PaidUsage.user_id, PaidUsage.billed_to, PaidUsage.model)
        .order_by(PaidUsage.user_id, PaidUsage.billed_to, PaidUsage.model)
    )
    rows = []
    for r in result.all():
        rows.append({
            "user_id": r.user_id,
            "billed_to": r.billed_to,
            "model": r.model,
            "prompt_tokens": int(r.prompt_tokens or 0),
            "completion_tokens": int(r.completion_tokens or 0),
            "total_tokens": int(r.total_tokens or 0),
            "cost_usd": r.cost_usd,
            "request_count": int(r.request_count or 0),
        })
    return rows


async def count_pending_quota_requests(db: AsyncSession) -> int:
    """Count pending quota requests (for sidebar badge)."""
    result = await db.execute(
        select(func.count(QuotaRequest.id)).where(
            QuotaRequest.status == QuotaRequestStatus.PENDING
        )
    )
    return result.scalar() or 0


# Scheduler Decision CRUD
async def create_scheduler_decision(
    db: AsyncSession,
    request_id: int,
    selected_backend_id: int,
    candidate_backends: Optional[list] = None,
    scores: Optional[dict] = None,
    user_deficit: Optional[float] = None,
    user_weight: Optional[float] = None,
    user_recent_usage: Optional[int] = None,
    hard_constraints_passed: Optional[list] = None,
    hard_constraints_failed: Optional[list] = None,
) -> SchedulerDecision:
    """Record a scheduler decision."""
    decision = SchedulerDecision(
        request_id=request_id,
        selected_backend_id=selected_backend_id,
        candidate_backends=candidate_backends,
        scores=scores,
        user_deficit=user_deficit,
        user_weight=user_weight,
        user_recent_usage=user_recent_usage,
        hard_constraints_passed=hard_constraints_passed,
        hard_constraints_failed=hard_constraints_failed,
    )
    db.add(decision)
    await db.flush()
    return decision


# Audit Search
def _build_request_filter_conditions(
    user_id: Optional[int] = None,
    model: Optional[str] = None,
    status: Optional[RequestStatus] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    search_text: Optional[str] = None,
    request_uuid: Optional[str] = None,
) -> list:
    """Build shared filter conditions for request queries."""
    conditions = []
    if user_id:
        conditions.append(Request.user_id == user_id)
    if model:
        conditions.append(Request.model == model)
    if status:
        conditions.append(Request.status == status)
    if start_date:
        conditions.append(Request.created_at >= start_date)
    if end_date:
        conditions.append(Request.created_at <= end_date)
    # Exact, indexed lookup of a single request (request_uuid is unique+indexed).
    # Used for deep-links like the DLP alerts table — resolves instantly instead
    # of the leading-wildcard content scan that search_text below performs.
    if request_uuid:
        conditions.append(Request.request_uuid == request_uuid)
    if search_text:
        conditions.append(
            or_(
                Request.prompt.ilike(f"%{search_text}%"),
                func.json_extract(Request.messages, "$").ilike(f"%{search_text}%"),
            )
        )
    return conditions


async def search_requests(
    db: AsyncSession,
    user_id: Optional[int] = None,
    model: Optional[str] = None,
    status: Optional[RequestStatus] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    search_text: Optional[str] = None,
    request_uuid: Optional[str] = None,
    cursor_before: Optional[int] = None,
    page: Optional[int] = None,
    last_page: bool = False,
    limit: int = 50,
) -> Tuple[List[Request], int]:
    """Search requests with hybrid pagination.

    Supports three modes:
    - page=N (1-indexed): OFFSET-based, for numbered page links (pages 1-20)
    - cursor_before=ID: keyset-based, for deep navigation via Next
    - last_page=True: fetch the final page of results
    - None of the above: first page (equivalent to page=1)
    """
    base_conditions = _build_request_filter_conditions(
        user_id, model, status, start_date, end_date, search_text, request_uuid
    )
    count_where = and_(*base_conditions) if base_conditions else True
    count_result = await db.execute(
        select(func.count(Request.id)).where(count_where)
    )
    total = count_result.scalar_one()

    conditions = list(base_conditions)

    if last_page:
        # Fetch the last N rows: query ascending, then reverse
        where_clause = and_(*conditions) if conditions else True
        query = (
            select(Request)
            .where(where_clause)
            .order_by(Request.id.asc())
            .limit(limit)
            .options(selectinload(Request.response))
        )
        result = await db.execute(query)
        requests = list(reversed(result.scalars().all()))
    elif cursor_before is not None:
        # Keyset pagination — constant time regardless of depth
        conditions.append(Request.id < cursor_before)
        where_clause = and_(*conditions) if conditions else True
        query = (
            select(Request)
            .where(where_clause)
            .order_by(Request.id.desc())
            .limit(limit)
            .options(selectinload(Request.response))
        )
        result = await db.execute(query)
        requests = list(result.scalars().all())
    else:
        # OFFSET-based for numbered pages (fast for early pages)
        offset = ((page or 1) - 1) * limit
        where_clause = and_(*conditions) if conditions else True
        query = (
            select(Request)
            .where(where_clause)
            .order_by(Request.id.desc())
            .offset(offset)
            .limit(limit)
            .options(selectinload(Request.response))
        )
        result = await db.execute(query)
        requests = list(result.scalars().all())

    return requests, total


async def iter_requests_batched(
    db: AsyncSession,
    user_id: Optional[int] = None,
    model: Optional[str] = None,
    status: Optional[RequestStatus] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    search_text: Optional[str] = None,
    batch_size: int = 1000,
):
    """Yield all matching requests in batches using keyset pagination.

    Memory-efficient: only one batch is loaded at a time.
    """
    conditions = _build_request_filter_conditions(
        user_id, model, status, start_date, end_date, search_text
    )
    cursor = None

    while True:
        batch_conditions = list(conditions)
        if cursor is not None:
            batch_conditions.append(Request.id < cursor)

        where_clause = and_(*batch_conditions) if batch_conditions else True
        query = (
            select(Request)
            .where(where_clause)
            .order_by(Request.id.desc())
            .limit(batch_size)
            .options(selectinload(Request.response))
        )
        result = await db.execute(query)
        batch = list(result.scalars().all())
        if not batch:
            break

        for req in batch:
            yield req

        cursor = batch[-1].id
        if len(batch) < batch_size:
            break


# User stats/detail queries
async def get_user_with_stats(db: AsyncSession, user_id: int) -> Optional[dict]:
    """Get user with usage statistics."""
    user = await get_user_by_id(db, user_id)
    if not user:
        return None

    # Total tokens (with input/output breakdown)
    token_result = await db.execute(
        select(
            func.coalesce(func.sum(Request.prompt_tokens), 0),
            func.coalesce(func.sum(Request.completion_tokens), 0),
            func.coalesce(func.sum(Request.total_tokens), 0),
        )
        .where(Request.user_id == user_id, Request.total_tokens.isnot(None))
    )
    token_row = token_result.one()
    prompt_tokens = int(token_row[0])
    completion_tokens = int(token_row[1])
    total_tokens = int(token_row[2])

    # Request count
    req_result = await db.execute(
        select(func.count(Request.id)).where(Request.user_id == user_id)
    )
    request_count = req_result.scalar_one()

    # Add archived offsets (requests deleted by retention)
    arch_result = await db.execute(
        select(
            Quota.archived_prompt_tokens,
            Quota.archived_completion_tokens,
            Quota.archived_total_tokens,
            Quota.archived_request_count,
        ).where(Quota.user_id == user_id)
    )
    arch_row = arch_result.first()
    if arch_row:
        prompt_tokens += int(arch_row[0])
        completion_tokens += int(arch_row[1])
        total_tokens += int(arch_row[2])
        request_count += int(arch_row[3])

    # Favorite models (top 5)
    model_result = await db.execute(
        select(Request.model, func.count(Request.id).label("cnt"))
        .where(Request.user_id == user_id)
        .group_by(Request.model)
        .order_by(func.count(Request.id).desc())
        .limit(5)
    )
    favorite_models = [(row[0], row[1]) for row in model_result.all()]

    # API key count
    key_result = await db.execute(
        select(func.count(ApiKey.id)).where(ApiKey.user_id == user_id)
    )
    api_key_count = key_result.scalar_one()

    # Quota
    quota = await get_user_quota(db, user_id)

    # API keys
    api_keys = await get_user_api_keys(db, user_id, include_revoked=True)

    return {
        "user": user,
        "total_tokens": total_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "request_count": request_count,
        "favorite_models": favorite_models,
        "api_key_count": api_key_count,
        "quota": quota,
        "api_keys": api_keys,
    }


async def get_user_monthly_usage(
    db: AsyncSession, user_id: int, months: int = 12
) -> List[dict]:
    """Get monthly token usage for a user."""
    from sqlalchemy import text

    query = text("""
        SELECT
            DATE_FORMAT(created_at, '%Y-%m') as month,
            COALESCE(SUM(prompt_tokens), 0) as prompt_tokens,
            COALESCE(SUM(completion_tokens), 0) as completion_tokens,
            COALESCE(SUM(total_tokens), 0) as tokens,
            COUNT(*) as requests
        FROM requests
        WHERE user_id = :user_id
          AND total_tokens IS NOT NULL
          AND created_at >= DATE_SUB(NOW(), INTERVAL :months MONTH)
        GROUP BY month
        ORDER BY month
    """)
    result = await db.execute(query, {"user_id": user_id, "months": months})
    return [
        {
            "month": row[0],
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "tokens": int(row[3]),
            "requests": int(row[4]),
        }
        for row in result.all()
    ]


async def get_all_api_keys(
    db: AsyncSession,
    skip: int = 0,
    limit: int = 100,
    search: Optional[str] = None,
    status_filter: Optional[str] = None,
    sort_by: Optional[str] = None,
    sort_dir: str = "desc",
    type_filter: Optional[str] = None,
) -> Tuple[List[ApiKey], int]:
    """Get all API keys with user info, paginated and sortable.

    type_filter: "service" for service keys only, "personal" for non-service only.
    """
    conditions = []
    if type_filter == "service":
        conditions.append(ApiKey.is_service.is_(True))
    elif type_filter == "personal":
        conditions.append(ApiKey.is_service.is_(False))
    if search:
        search_pattern = f"%{search}%"
        conditions.append(
            or_(
                ApiKey.name.ilike(search_pattern),
                ApiKey.key_prefix.ilike(search_pattern),
                User.username.ilike(search_pattern),
                User.email.ilike(search_pattern),
            )
        )
    if status_filter:
        conditions.append(ApiKey.status == ApiKeyStatus(status_filter))

    base_query = select(ApiKey).join(User, ApiKey.user_id == User.id)
    count_query = select(func.count(ApiKey.id)).join(User, ApiKey.user_id == User.id)

    if conditions:
        where_clause = and_(*conditions)
        base_query = base_query.where(where_clause)
        count_query = count_query.where(where_clause)

    count_result = await db.execute(count_query)
    total = count_result.scalar_one()

    # Determine sort order
    asc = sort_dir.lower() == "asc"
    if sort_by == "last_used":
        if asc:
            order = [case((ApiKey.last_used_at.is_(None), 1), else_=0), ApiKey.last_used_at.asc()]
        else:
            order = [case((ApiKey.last_used_at.is_(None), 1), else_=0), ApiKey.last_used_at.desc()]
    elif sort_by == "usage":
        order = [ApiKey.usage_count.asc() if asc else ApiKey.usage_count.desc()]
    else:
        # Default: created_at
        order = [ApiKey.created_at.asc() if asc else ApiKey.created_at.desc()]

    query = (
        base_query
        .options(selectinload(ApiKey.user).selectinload(User.group))
        .order_by(*order)
        .offset(skip)
        .limit(limit)
    )
    result = await db.execute(query)
    return list(result.scalars().all()), total


async def update_user(db: AsyncSession, user_id: int, **kwargs) -> Optional[User]:
    """Update user fields.

    Setting group_id here settles the account's classification: an
    administrator choosing a group is a deliberate decision, and it must not be
    overwritten later by the group inferred from the directory's jobTitle when
    that user next signs in (see azure_auth.find_or_create_azure_user).
    """
    result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.id == user_id)
    )
    user = result.scalar_one_or_none()
    if not user:
        return None
    for key, value in kwargs.items():
        if hasattr(user, key):
            setattr(user, key, value)
    if kwargs.get("group_id") is not None:
        user.group_classified = True
    await db.flush()
    return user


# Blog CRUD
async def get_published_blog_posts(db: AsyncSession) -> List[BlogPost]:
    """Get published blog posts ordered by published_at desc."""
    result = await db.execute(
        select(BlogPost)
        .options(selectinload(BlogPost.author))
        .where(
            and_(
                BlogPost.is_published.is_(True),
                BlogPost.deleted_at.is_(None),
            )
        )
        .order_by(BlogPost.published_at.desc())
    )
    return list(result.scalars().all())


async def get_website_published_blog_posts(db: AsyncSession) -> List[BlogPost]:
    """Get posts selected for the public mindrouter.ai site, newest first.

    These back the generated blog index / RSS feed on mindrouter.ai. A post
    must be app-published, not soft-deleted, and explicitly website-selected.
    """
    result = await db.execute(
        select(BlogPost)
        .options(selectinload(BlogPost.author))
        .where(
            and_(
                BlogPost.website_published.is_(True),
                BlogPost.is_published.is_(True),
                BlogPost.deleted_at.is_(None),
            )
        )
        .order_by(BlogPost.published_at.desc())
    )
    return list(result.scalars().all())


async def get_blog_post_by_slug(db: AsyncSession, slug: str) -> Optional[BlogPost]:
    """Get a single published blog post by slug."""
    result = await db.execute(
        select(BlogPost)
        .options(selectinload(BlogPost.author))
        .where(
            and_(
                BlogPost.slug == slug,
                BlogPost.is_published.is_(True),
                BlogPost.deleted_at.is_(None),
            )
        )
    )
    return result.scalar_one_or_none()


async def get_all_blog_posts(db: AsyncSession) -> List[BlogPost]:
    """Get all blog posts including drafts (admin)."""
    result = await db.execute(
        select(BlogPost)
        .options(selectinload(BlogPost.author))
        .where(BlogPost.deleted_at.is_(None))
        .order_by(BlogPost.created_at.desc())
    )
    return list(result.scalars().all())


async def get_blog_post_by_id(db: AsyncSession, post_id: int) -> Optional[BlogPost]:
    """Get a blog post by ID (admin)."""
    result = await db.execute(
        select(BlogPost)
        .options(selectinload(BlogPost.author))
        .where(
            and_(
                BlogPost.id == post_id,
                BlogPost.deleted_at.is_(None),
            )
        )
    )
    return result.scalar_one_or_none()


async def create_blog_post(
    db: AsyncSession,
    title: str,
    slug: str,
    content: str,
    excerpt: Optional[str],
    author_id: int,
    is_published: bool = False,
) -> BlogPost:
    """Create a new blog post."""
    post = BlogPost(
        title=title,
        slug=slug,
        content=content,
        excerpt=excerpt,
        author_id=author_id,
        is_published=is_published,
        published_at=datetime.now(timezone.utc) if is_published else None,
    )
    db.add(post)
    await db.flush()
    return post


async def update_blog_post(db: AsyncSession, post_id: int, **kwargs) -> Optional[BlogPost]:
    """Update a blog post's fields."""
    result = await db.execute(
        select(BlogPost).where(
            and_(BlogPost.id == post_id, BlogPost.deleted_at.is_(None))
        )
    )
    post = result.scalar_one_or_none()
    if not post:
        return None
    for key, value in kwargs.items():
        if hasattr(post, key):
            setattr(post, key, value)
    await db.flush()
    return post


async def delete_blog_post(db: AsyncSession, post_id: int) -> bool:
    """Soft delete a blog post."""
    result = await db.execute(
        select(BlogPost).where(
            and_(BlogPost.id == post_id, BlogPost.deleted_at.is_(None))
        )
    )
    post = result.scalar_one_or_none()
    if post:
        post.deleted_at = datetime.now(timezone.utc)
        await db.flush()
        return True
    return False


# IP Tracking queries
async def get_api_key_last_ips_batch(
    db: AsyncSession, api_key_ids: List[int]
) -> dict:
    """Get the most recent client_ip for each API key. Returns {api_key_id: ip}."""
    if not api_key_ids:
        return {}
    from sqlalchemy import bindparam, text

    # Coerce to int (defensive) and pass as an expanding bind parameter rather
    # than string-joining ids into the SQL text.
    key_ids = [int(kid) for kid in api_key_ids]
    query = text("""
        SELECT r.api_key_id, r.client_ip
        FROM requests r
        INNER JOIN (
            SELECT api_key_id, MAX(created_at) as max_created
            FROM requests
            WHERE api_key_id IN :api_key_ids AND client_ip IS NOT NULL
            GROUP BY api_key_id
        ) latest ON r.api_key_id = latest.api_key_id AND r.created_at = latest.max_created
        WHERE r.client_ip IS NOT NULL
    """).bindparams(bindparam("api_key_ids", expanding=True))
    result = await db.execute(query, {"api_key_ids": key_ids})
    return {row[0]: row[1] for row in result.all()}


async def get_user_recent_ips(
    db: AsyncSession, user_id: int, days: int = 90
) -> List[Tuple]:
    """Get recent IPs for a user. Returns list of (ip, last_seen, count)."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    result = await db.execute(
        select(
            Request.client_ip,
            func.max(Request.created_at).label("last_seen"),
            func.count(Request.id).label("req_count"),
        )
        .where(
            and_(
                Request.user_id == user_id,
                Request.created_at >= cutoff,
                Request.client_ip.isnot(None),
            )
        )
        .group_by(Request.client_ip)
        .order_by(func.max(Request.created_at).desc())
    )
    return [(row[0], row[1], row[2]) for row in result.all()]


# AppConfig CRUD
async def get_config(db: AsyncSession, key: str) -> Optional[str]:
    """Get a raw config value (JSON string) by key."""
    result = await db.execute(select(AppConfig.value).where(AppConfig.key == key))
    return result.scalar_one_or_none()


async def get_config_json(db: AsyncSession, key: str, default: Any = None) -> Any:
    """Get a config value parsed from JSON."""
    raw = await get_config(db, key)
    if raw is None:
        return default
    try:
        return _json.loads(raw)
    except (ValueError, TypeError):
        return default


async def set_config(
    db: AsyncSession, key: str, value: Any, description: Optional[str] = None
) -> None:
    """Upsert a config value (JSON-encodes the value)."""
    json_value = _json.dumps(value)
    result = await db.execute(select(AppConfig).where(AppConfig.key == key))
    existing = result.scalar_one_or_none()
    if existing:
        existing.value = json_value
        if description is not None:
            existing.description = description
    else:
        row = AppConfig(key=key, value=json_value, description=description)
        db.add(row)
    await db.flush()


# ---------------------------------------------------------------------------
# Use Agreement helpers
# ---------------------------------------------------------------------------


async def get_agreement(db: AsyncSession) -> dict:
    """Return the current use agreement text and version."""
    version = await get_config_json(db, "agreement.version", None)
    text = await get_config_json(db, "agreement.text", "")
    return {"version": int(version) if version is not None else None, "text": text}


async def set_agreement_text(db: AsyncSession, text: str, bump_version: bool = False) -> int:
    """Update agreement text and optionally bump the version (forces re-acceptance)."""
    await set_config(db, "agreement.text", text, description="Use agreement HTML content")
    version = int(await get_config_json(db, "agreement.version", 1))
    if bump_version:
        version += 1
        await set_config(db, "agreement.version", version, description="Current use agreement version number")
    return version


async def accept_agreement(db: AsyncSession, user_id: int, version: int) -> None:
    """Record that a user accepted a specific agreement version."""
    await db.execute(
        update(User)
        .where(User.id == user_id)
        .values(
            agreement_version_accepted=version,
            agreement_accepted_at=datetime.now(timezone.utc),
        )
    )
    await db.flush()


# ---------------------------------------------------------------------------
# Email helpers
# ---------------------------------------------------------------------------


async def create_email_log(
    db: AsyncSession,
    subject: str,
    sent_by: int,
    recipient_count: int,
    body_preview: Optional[str] = None,
    blog_post_id: Optional[int] = None,
    audience: Optional[str] = None,
) -> EmailLog:
    """Create an email log entry."""
    log = EmailLog(
        subject=subject,
        body_preview=(body_preview or "")[:500],
        recipient_count=recipient_count,
        sent_by=sent_by,
        blog_post_id=blog_post_id,
        audience=audience,
        status="pending",
    )
    db.add(log)
    await db.flush()
    return log


async def update_email_log(
    db: AsyncSession, log_id: int, **kwargs
) -> None:
    """Update email log fields."""
    result = await db.execute(select(EmailLog).where(EmailLog.id == log_id))
    log = result.scalar_one_or_none()
    if log:
        for k, v in kwargs.items():
            setattr(log, k, v)
        await db.flush()


async def get_email_logs(
    db: AsyncSession, limit: int = 20
) -> List[EmailLog]:
    """Get recent email log entries."""
    result = await db.execute(
        select(EmailLog)
        .options(selectinload(EmailLog.sender), selectinload(EmailLog.blog_post))
        .order_by(EmailLog.created_at.desc())
        .limit(limit)
    )
    return list(result.scalars().all())


# Who a bulk email goes to. "direct" leaves out accounts that exist only because
# a registered app (e.g. VandalChat) provisioned them: people who have never
# signed in to MindRouter itself (users.last_direct_login_at IS NULL).
EMAIL_AUDIENCE_ALL = "all"
EMAIL_AUDIENCE_DIRECT = "direct"
EMAIL_AUDIENCES = (EMAIL_AUDIENCE_ALL, EMAIL_AUDIENCE_DIRECT)
EMAIL_AUDIENCE_LABELS = {
    EMAIL_AUDIENCE_ALL: "Everyone",
    EMAIL_AUDIENCE_DIRECT: "Direct MindRouter users",
}


async def get_emailable_users(
    db: AsyncSession,
    group_ids: Optional[List[int]] = None,
    user_ids: Optional[List[int]] = None,
    exclude_blog_optout: bool = False,
    audience: str = EMAIL_AUDIENCE_ALL,
) -> List[User]:
    """Get active users for emailing, optionally filtered by group/user IDs.

    ``audience`` is one of EMAIL_AUDIENCES; "direct" keeps only people who have
    signed in to MindRouter itself. An unknown value raises, so a typo can
    never widen a send to everyone.

    If exclude_blog_optout=True, exclude users who set email_optout preference.
    """
    if audience not in EMAIL_AUDIENCES:
        raise ValueError(f"unknown email audience: {audience!r}")
    stmt = select(User).options(selectinload(User.group)).where(
        User.is_active == True,  # noqa: E712
        User.email.isnot(None),
        User.email != "",
    )
    if audience == EMAIL_AUDIENCE_DIRECT:
        stmt = stmt.where(User.last_direct_login_at.isnot(None))
    if group_ids:
        stmt = stmt.where(User.group_id.in_(group_ids))
    if user_ids:
        stmt = stmt.where(User.id.in_(user_ids))

    result = await db.execute(stmt)
    users = list(result.scalars().all())

    if exclude_blog_optout and users:
        # Get opted-out user IDs from AppConfig
        optout_keys = [f"user.{u.id}.email_optout" for u in users]
        cfg_result = await db.execute(
            select(AppConfig.key, AppConfig.value).where(AppConfig.key.in_(optout_keys))
        )
        opted_out_ids = set()
        for key, value in cfg_result.all():
            if value and value.strip('"').lower() in ("true", "1", "on"):
                # Extract user_id from key "user.{id}.email_optout"
                parts = key.split(".")
                if len(parts) == 3:
                    try:
                        opted_out_ids.add(int(parts[1]))
                    except ValueError:
                        pass
        users = [u for u in users if u.id not in opted_out_ids]

    return users


async def get_blog_email_log(db: AsyncSession, blog_post_id: int) -> Optional[EmailLog]:
    """Get the most recent email log for a blog post."""
    result = await db.execute(
        select(EmailLog)
        .where(EmailLog.blog_post_id == blog_post_id)
        .order_by(EmailLog.created_at.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# Node drain helpers
# ---------------------------------------------------------------------------


async def get_active_request_count_for_node_backends(
    db: AsyncSession, backend_ids: List[int]
) -> int:
    """Sum current_concurrent across the given backends."""
    if not backend_ids:
        return 0
    result = await db.execute(
        select(func.coalesce(func.sum(Backend.current_concurrent), 0)).where(
            Backend.id.in_(backend_ids)
        )
    )
    return int(result.scalar())


# ---------------------------------------------------------------------------
# Public stats queries (status page)
# ---------------------------------------------------------------------------

_TREND_BUCKETS = {
    "hour":  (3600,       60),
    "day":   (86400,      900),
    "week":  (604800,     3600),
    "month": (2592000,    21600),
    "year":  (31536000,   86400),
}

# In-memory TTL cache for trend queries.  Week/month/year scans are expensive
# (millions of rows) but the data changes slowly, so we cache results.
_TREND_CACHE_TTL = {
    "hour":  60,     # 1 min  – buckets are 60s
    "day":   120,    # 2 min  – buckets are 15 min
    "week":  300,    # 5 min  – buckets are 1 h
    "month": 600,    # 10 min – buckets are 6 h
    "year":  900,    # 15 min – buckets are 24 h
}
_trend_cache: Dict[str, tuple] = {}  # key -> (expire_ts, data)


async def get_global_token_total(db: AsyncSession, include_offset: bool = True) -> dict:
    """Total tokens ever served (all users, all time).

    Sums live requests + archived offsets (from retention deletions) so
    the total stays correct across retention cycles.

    When *include_offset* is True (the default), the ``stats.token_offset``
    value from app_config is added to the totals.  This lets the homepage
    reflect historical usage from before the current database without
    polluting per-model or per-user metrics.

    Returns {prompt_tokens, completion_tokens, total_tokens}.
    """
    result = await db.execute(
        select(
            func.coalesce(func.sum(Request.prompt_tokens), 0),
            func.coalesce(func.sum(Request.completion_tokens), 0),
            func.coalesce(func.sum(Request.total_tokens), 0),
        )
        .where(Request.total_tokens.isnot(None))
    )
    row = result.one()
    totals = {
        "prompt_tokens": int(row[0]),
        "completion_tokens": int(row[1]),
        "total_tokens": int(row[2]),
    }

    arch_result = await db.execute(
        select(
            func.coalesce(func.sum(ModelArchivedStats.archived_prompt_tokens), 0),
            func.coalesce(func.sum(ModelArchivedStats.archived_completion_tokens), 0),
            func.coalesce(func.sum(ModelArchivedStats.archived_total_tokens), 0),
        )
    )
    arch_row = arch_result.one()
    totals["prompt_tokens"] += int(arch_row[0])
    totals["completion_tokens"] += int(arch_row[1])
    totals["total_tokens"] += int(arch_row[2])

    if include_offset:
        offset = await get_config_json(db, "stats.token_offset", 0)
        if offset:
            totals["total_tokens"] += int(offset)

    return totals


def _bucket_iso(unix_ts: int) -> str:
    """Convert a UTC unix timestamp to an ISO 8601 string with Z suffix."""
    return datetime.fromtimestamp(unix_ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def get_token_trend(
    db: AsyncSession, range_name: str = "day"
) -> List[dict]:
    """Token counts bucketed over time for trend chart."""
    cache_key = f"token_trend:{range_name}"
    cached = _trend_cache.get(cache_key)
    if cached and cached[0] > _time.monotonic():
        return cached[1]

    since_sec, bucket_sec = _TREND_BUCKETS.get(range_name, _TREND_BUCKETS["day"])
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=since_sec)

    from sqlalchemy import text
    stmt = text(
        "SELECT"
        "  FLOOR(UNIX_TIMESTAMP(CONVERT_TZ(created_at, '+00:00', '+00:00')) / :bucket) * :bucket AS bucket_ts,"
        "  COALESCE(SUM(prompt_tokens), 0) AS prompt_v,"
        "  COALESCE(SUM(completion_tokens), 0) AS completion_v,"
        "  COALESCE(SUM(total_tokens), 0) AS v"
        " FROM requests"
        " WHERE created_at >= :cutoff AND total_tokens IS NOT NULL"
        " GROUP BY bucket_ts"
        " ORDER BY bucket_ts"
    )
    result = await db.execute(stmt, {"bucket": bucket_sec, "cutoff": cutoff})
    data = [
        {
            "t": _bucket_iso(int(row[0])),
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "v": int(row[3]),
        }
        for row in result.all()
    ]

    ttl = _TREND_CACHE_TTL.get(range_name, 120)
    _trend_cache[cache_key] = (_time.monotonic() + ttl, data)
    return data


async def get_active_users_trend(
    db: AsyncSession, range_name: str = "day"
) -> List[dict]:
    """Distinct user counts bucketed over time for trend chart."""
    cache_key = f"active_users_trend:{range_name}"
    cached = _trend_cache.get(cache_key)
    if cached and cached[0] > _time.monotonic():
        return cached[1]

    since_sec, bucket_sec = _TREND_BUCKETS.get(range_name, _TREND_BUCKETS["day"])
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=since_sec)

    from sqlalchemy import text
    stmt = text(
        "SELECT"
        "  FLOOR(UNIX_TIMESTAMP(CONVERT_TZ(created_at, '+00:00', '+00:00')) / :bucket) * :bucket AS bucket_ts,"
        "  COUNT(DISTINCT user_id) AS v"
        " FROM requests"
        " WHERE created_at >= :cutoff"
        " GROUP BY bucket_ts"
        " ORDER BY bucket_ts"
    )
    result = await db.execute(stmt, {"bucket": bucket_sec, "cutoff": cutoff})
    data = [
        {"t": _bucket_iso(int(row[0])), "v": int(row[1])}
        for row in result.all()
    ]

    ttl = _TREND_CACHE_TTL.get(range_name, 120)
    _trend_cache[cache_key] = (_time.monotonic() + ttl, data)
    return data


async def get_top_active_users(
    db: AsyncSession, window_seconds: int = 3600, limit: int = 10
) -> List[dict]:
    """Get top users by total tokens within a time window.

    Returns up to `limit` users sorted descending by total_tokens,
    with per-user stats: username, group, status, top model, request count,
    input/output tokens, and most-used API key.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)

    # Aggregate per-user token usage and request counts
    stmt = (
        select(
            Request.user_id,
            func.coalesce(func.sum(Request.total_tokens), 0).label("total_tokens"),
            func.coalesce(func.sum(Request.prompt_tokens), 0).label("prompt_tokens"),
            func.coalesce(func.sum(Request.completion_tokens), 0).label("completion_tokens"),
            func.count(Request.id).label("request_count"),
        )
        .where(
            and_(
                Request.created_at >= cutoff,
                Request.total_tokens.isnot(None),
            )
        )
        .group_by(Request.user_id)
        .order_by(func.sum(Request.total_tokens).desc())
        .limit(limit)
    )
    result = await db.execute(stmt)
    rows = result.all()

    if not rows:
        return []

    user_ids = [row[0] for row in rows]

    # Fetch user objects with groups
    user_result = await db.execute(
        select(User).options(selectinload(User.group)).where(User.id.in_(user_ids))
    )
    users_by_id = {u.id: u for u in user_result.scalars().all()}

    # Top model per user in the window
    model_stmt = (
        select(
            Request.user_id,
            Request.model,
            func.count(Request.id).label("cnt"),
        )
        .where(
            and_(
                Request.created_at >= cutoff,
                Request.user_id.in_(user_ids),
            )
        )
        .group_by(Request.user_id, Request.model)
    )
    model_result = await db.execute(model_stmt)
    top_model_by_user: dict[int, str] = {}
    model_counts: dict[int, dict[str, int]] = {}
    for uid, model_name, cnt in model_result.all():
        model_counts.setdefault(uid, {})
        model_counts[uid][model_name] = cnt
    for uid, models in model_counts.items():
        top_model_by_user[uid] = max(models, key=models.get)

    # Most-used API key per user in the window
    key_stmt = (
        select(
            Request.user_id,
            Request.api_key_id,
            func.count(Request.id).label("cnt"),
        )
        .where(
            and_(
                Request.created_at >= cutoff,
                Request.user_id.in_(user_ids),
            )
        )
        .group_by(Request.user_id, Request.api_key_id)
    )
    key_result = await db.execute(key_stmt)
    top_key_by_user: dict[int, int] = {}
    key_counts: dict[int, dict[int, int]] = {}
    for uid, key_id, cnt in key_result.all():
        key_counts.setdefault(uid, {})
        key_counts[uid][key_id] = cnt
    for uid, keys in key_counts.items():
        top_key_by_user[uid] = max(keys, key=keys.get)

    # Fetch API key prefixes
    all_key_ids = list(top_key_by_user.values())
    key_prefix_map: dict[int, str] = {}
    if all_key_ids:
        kp_result = await db.execute(
            select(ApiKey.id, ApiKey.key_prefix, ApiKey.name).where(ApiKey.id.in_(all_key_ids))
        )
        for kid, prefix, kname in kp_result.all():
            key_prefix_map[kid] = kname or prefix or str(kid)

    # Build result
    out = []
    for row in rows:
        uid = row[0]
        user = users_by_id.get(uid)
        if not user:
            continue
        top_key_id = top_key_by_user.get(uid)
        out.append({
            "user_id": uid,
            "username": user.username,
            "full_name": user.full_name or "",
            "group_name": user.group.display_name if user.group else "—",
            "account_type": user.account_type,
            "is_active": user.is_active,
            "top_model": top_model_by_user.get(uid, "—"),
            "request_count": int(row[4]),
            "prompt_tokens": int(row[2]),
            "completion_tokens": int(row[3]),
            "total_tokens": int(row[1]),
            "top_api_key_id": top_key_id,
            "top_api_key_name": key_prefix_map.get(top_key_id, "—") if top_key_id else "—",
        })

    return out


async def cancel_active_requests_for_backends(
    db: AsyncSession, backend_ids: List[int]
) -> int:
    """Cancel all PROCESSING requests on the given backends and reset counters."""
    if not backend_ids:
        return 0
    now = datetime.now(timezone.utc)
    result = await db.execute(
        update(Request)
        .where(
            and_(
                Request.backend_id.in_(backend_ids),
                Request.status == RequestStatus.PROCESSING,
            )
        )
        .values(
            status=RequestStatus.CANCELLED,
            completed_at=now,
            error_message="Force-drained: node taken offline by admin",
        )
    )
    cancelled = result.rowcount
    # Reset concurrency counters
    await db.execute(
        update(Backend)
        .where(Backend.id.in_(backend_ids))
        .values(current_concurrent=0)
    )
    await db.flush()
    return cancelled


# ---------------------------------------------------------------------------
# Configuration Backup & Restore
# ---------------------------------------------------------------------------

# Tables to export in FK dependency order, with their unique-key column(s)
_CONFIG_TABLES = [
    (Group, "name"),
    (AppConfig, "key"),
    (BlogPost, "slug"),
    (Node, "name"),
    (Backend, "name"),
    (Model, None),          # unique on (backend_id, name) — handled specially
    (GPUDevice, None),      # unique on (node_id, gpu_index) — handled specially
    (User, "username"),
    (ApiKey, "key_hash"),
    (Quota, "user_id"),
]

# Backend runtime fields to reset on import
_BACKEND_RUNTIME_DEFAULTS = {
    "current_concurrent": 0,
    "consecutive_failures": 0,
    "last_health_check": None,
    "last_success": None,
    "live_failure_count": 0,
    "circuit_open_until": None,
    "latency_ema_ms": None,
    "ttft_ema_ms": None,
}


def _row_to_dict(row) -> dict:
    """Convert a SQLAlchemy model instance to a JSON-safe dict."""
    d = {}
    for col in row.__table__.columns:
        val = getattr(row, col.name)
        if isinstance(val, datetime):
            val = val.isoformat()
        elif isinstance(val, PyEnum):
            val = val.value
        d[col.name] = val
    return d


# Credential material in the config export.  A full export is a restore
# source and must keep these; a redacted export is for read-only oversight.
_SECRET_TABLE_COLUMNS = {
    "users": {"password_hash"},
    # assertion_secret_hash is the retired SHA-256 of the per-key assertion
    # secret (migration 098); the signed-identity path was removed, but the
    # column still exists on keys promoted before its removal and may hold a
    # credential-shaped digest. Keep it out of an export.
    "api_keys": {"key_hash", "key_sha256", "assertion_secret_hash"},
    # sidecar_key is a PLAINTEXT shared secret, not a hash: it authenticates
    # every GPU node's sidecar (X-Sidecar-Key) and gates /ollama/pull and
    # /ollama/delete.  Every other surface returns only `sidecar_key_set: bool`;
    # this export was the one place emitting the raw value.
    "nodes": {"sidecar_key"},
    # backend api_key is a PLAINTEXT outbound credential sent as
    # ``Authorization: Bearer`` on every inference call to the backend
    # (migration 099). Redacted from a read-only export like the others; a
    # full (admin) export keeps it so the dump stays a valid restore source.
    "backends": {"api_key"},
}

# app_config values that are secrets.  Deliberately NOT matching bare "token":
# ocr.max_tokens, stats.token_offset and vid.token_cost_per_second are settings,
# not credentials.
_SECRET_CONFIG_KEY_RE = re.compile(
    r"password|secret|api_key|private|credential", re.IGNORECASE
)

_REDACTED = None  # secrets are nulled, not replaced with a marker string


def _redact_row(table_name: str, row: dict) -> dict:
    """Null out credential material in one exported row."""
    for col in _SECRET_TABLE_COLUMNS.get(table_name, ()):
        if col in row:
            row[col] = _REDACTED
    if table_name == "app_config" and _SECRET_CONFIG_KEY_RE.search(str(row.get("key", ""))):
        row["value"] = _REDACTED
    return row


async def export_config_tables(db: AsyncSession, redact_secrets: bool = False) -> dict:
    """Export all configuration tables as a dict suitable for JSON serialization.

    ``redact_secrets`` nulls credential material — local-account password
    hashes, API key hashes, and secret-valued app_config rows (SMTP password,
    provider API keys).  Use it for any caller who should be able to review
    configuration without walking away with credentials; a redacted dump is
    NOT a valid restore source and import_config_tables refuses it.
    """
    from backend.app.settings import get_settings

    data = {
        "metadata": {
            "version": get_settings().app_version,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "tables": [cls.__tablename__ for cls, _ in _CONFIG_TABLES],
            "redacted": redact_secrets,
        }
    }

    for model_cls, _ in _CONFIG_TABLES:
        result = await db.execute(select(model_cls))
        rows = result.scalars().all()
        table_name = model_cls.__tablename__
        exported = [_row_to_dict(r) for r in rows]
        if redact_secrets:
            exported = [_redact_row(table_name, r) for r in exported]
        data[table_name] = exported

    return data


class RedactedBackupError(ValueError):
    """Raised when a restore is attempted from a redacted export."""


async def import_config_tables(db: AsyncSession, data: dict) -> dict:
    """Import configuration from a backup dict. Returns summary with inserted/skipped counts.

    Refuses a redacted export: its credential columns are null, so restoring
    from one would create local accounts with no password hash and API keys
    with no hash at all.
    """
    if isinstance(data.get("metadata"), dict) and data["metadata"].get("redacted"):
        raise RedactedBackupError(
            "This backup was downloaded without credentials and cannot be restored. "
            "Use a full export taken by an administrator."
        )

    # Image access is tri-state since migration 075; a pre-075 backup encodes
    # "never granted" as an explicit force-OFF for nearly every user, which
    # would hard-deny the whole user base if restored into a fresh database.
    from backend.app.services.feature_access import normalize_legacy_image_access

    normalize_legacy_image_access(data)

    summary: dict[str, dict[str, int]] = {}

    for model_cls, unique_col in _CONFIG_TABLES:
        table_name = model_cls.__tablename__
        rows = data.get(table_name, [])
        inserted = 0
        skipped = 0

        for row_data in rows:
            # Check if row already exists by unique key
            exists = False
            if unique_col:
                pk_val = row_data.get(unique_col)
                if pk_val is not None:
                    if unique_col == "key":
                        # AppConfig uses 'key' as primary key
                        existing = await db.execute(
                            select(model_cls).where(model_cls.key == pk_val)
                        )
                    else:
                        existing = await db.execute(
                            select(model_cls).where(
                                getattr(model_cls, unique_col) == pk_val
                            )
                        )
                    exists = existing.scalars().first() is not None
            elif model_cls is Model:
                # Unique on (backend_id, name)
                bid = row_data.get("backend_id")
                mname = row_data.get("name")
                if bid and mname:
                    existing = await db.execute(
                        select(Model).where(
                            and_(Model.backend_id == bid, Model.name == mname)
                        )
                    )
                    exists = existing.scalars().first() is not None
            elif model_cls is GPUDevice:
                # Unique on (node_id, gpu_index)
                nid = row_data.get("node_id")
                gidx = row_data.get("gpu_index")
                if nid is not None and gidx is not None:
                    existing = await db.execute(
                        select(GPUDevice).where(
                            and_(
                                GPUDevice.node_id == nid,
                                GPUDevice.gpu_index == gidx,
                            )
                        )
                    )
                    exists = existing.scalars().first() is not None

            if exists:
                skipped += 1
                continue

            # Prepare row data — convert ISO strings back to datetimes
            clean = {}
            col_types = {c.name: c for c in model_cls.__table__.columns}
            for col_name, val in row_data.items():
                if col_name not in col_types:
                    continue
                col = col_types[col_name]
                if val is None:
                    clean[col_name] = None
                elif isinstance(col.type, SADateTime) and isinstance(val, str):
                    try:
                        clean[col_name] = datetime.fromisoformat(val)
                    except (ValueError, TypeError):
                        clean[col_name] = None
                else:
                    clean[col_name] = val

            # Reset backend runtime state
            if model_cls is Backend:
                clean.update(_BACKEND_RUNTIME_DEFAULTS)

            obj = model_cls(**clean)
            db.add(obj)
            try:
                await db.flush()
                inserted += 1
            except Exception:
                await db.rollback()
                skipped += 1

        summary[table_name] = {"inserted": inserted, "skipped": skipped}

    await db.commit()
    return summary


# ---------------------------------------------------------------------------
# Admin Audit Log
# ---------------------------------------------------------------------------

async def log_admin_action(
    db: AsyncSession,
    user_id: int,
    action: str,
    entity_type: str,
    entity_id: Optional[str] = None,
    before_value: Optional[dict] = None,
    after_value: Optional[dict] = None,
    ip_address: Optional[str] = None,
    detail: Optional[str] = None,
) -> AdminAuditLog:
    """Record an admin action to the persistent audit log."""
    entry = AdminAuditLog(
        user_id=user_id,
        action=action,
        entity_type=entity_type,
        entity_id=str(entity_id) if entity_id is not None else None,
        before_value=before_value,
        after_value=after_value,
        ip_address=ip_address,
        detail=detail,
    )
    db.add(entry)
    await db.flush()
    return entry


async def get_admin_audit_log(
    db: AsyncSession,
    user_id: Optional[int] = None,
    action: Optional[str] = None,
    entity_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[List[AdminAuditLog], int]:
    """Query the admin audit log with filters and pagination."""
    query = select(AdminAuditLog).options(selectinload(AdminAuditLog.user))
    count_query = select(func.count(AdminAuditLog.id))

    if user_id is not None:
        query = query.where(AdminAuditLog.user_id == user_id)
        count_query = count_query.where(AdminAuditLog.user_id == user_id)
    if action is not None:
        query = query.where(AdminAuditLog.action == action)
        count_query = count_query.where(AdminAuditLog.action == action)
    if entity_type is not None:
        query = query.where(AdminAuditLog.entity_type == entity_type)
        count_query = count_query.where(AdminAuditLog.entity_type == entity_type)

    total = (await db.execute(count_query)).scalar() or 0
    result = await db.execute(
        query.order_by(AdminAuditLog.timestamp.desc()).offset(skip).limit(limit)
    )
    return list(result.scalars().all()), total


# ---------------------------------------------------------------------------
# Registry version (cross-worker synchronization)
# ---------------------------------------------------------------------------


async def get_registry_version(db: AsyncSession) -> int:
    """Read the current registry version (single-row table)."""
    result = await db.execute(
        select(RegistryMeta.version).where(RegistryMeta.id == 1)
    )
    return result.scalar_one_or_none() or 0


async def bump_registry_version(db: AsyncSession) -> None:
    """Atomically increment the registry version."""
    await db.execute(
        update(RegistryMeta)
        .where(RegistryMeta.id == 1)
        .values(version=RegistryMeta.version + 1)
    )
    await db.flush()


# ---------------------------------------------------------------------------
# DLP Alerts
# ---------------------------------------------------------------------------


async def create_dlp_alert(
    db: AsyncSession,
    request_id: Optional[int],
    user_id: Optional[int],
    severity: str,
    scanner: str,
    categories: Optional[list] = None,
    entities: Optional[list] = None,
    confidence: Optional[float] = None,
    scan_latency_ms: Optional[int] = None,
    detail: Optional[str] = None,
) -> DlpAlert:
    """Create a new DLP alert."""
    alert = DlpAlert(
        request_id=request_id,
        user_id=user_id,
        severity=severity,
        scanner=scanner,
        categories=categories,
        entities=entities,
        confidence=confidence,
        scan_latency_ms=scan_latency_ms,
        detail=detail,
    )
    db.add(alert)
    await db.flush()
    return alert


async def get_dlp_alerts(
    db: AsyncSession,
    severity: Optional[str] = None,
    scanner: Optional[str] = None,
    user_id: Optional[int] = None,
    search: Optional[str] = None,
    acknowledged: Optional[bool] = None,
    start_at: Optional[datetime] = None,
    end_at: Optional[datetime] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[List[DlpAlert], int]:
    """Query DLP alerts with filters and pagination.

    start_at/end_at bound scanned_at (inclusive lower, exclusive upper) for the
    admin export's date-range filter."""
    query = select(DlpAlert).options(
        selectinload(DlpAlert.user),
        selectinload(DlpAlert.acknowledger),
        # Needed so the alerts table can deep-link each row to its request's
        # audit-log entry (request.request_uuid) without an async lazy-load.
        selectinload(DlpAlert.request),
    )
    count_query = select(func.count(DlpAlert.id))

    # Truthiness, not `is not None`: the filter form submits "" for its "All"
    # options, and an equality test against "" matches no row.
    if severity:
        query = query.where(DlpAlert.severity == severity)
        count_query = count_query.where(DlpAlert.severity == severity)
    if scanner:
        query = query.where(DlpAlert.scanner == scanner)
        count_query = count_query.where(DlpAlert.scanner == scanner)
    if user_id is not None:
        query = query.where(DlpAlert.user_id == user_id)
        count_query = count_query.where(DlpAlert.user_id == user_id)
    if acknowledged is not None:
        query = query.where(DlpAlert.acknowledged == acknowledged)
        count_query = count_query.where(DlpAlert.acknowledged == acknowledged)
    if search:
        like_pat = f"%{search}%"
        filt = or_(
            DlpAlert.detail.ilike(like_pat),
            DlpAlert.severity.ilike(like_pat),
            DlpAlert.scanner.ilike(like_pat),
            cast(DlpAlert.categories, String).ilike(like_pat),
        )
        query = query.where(filt)
        count_query = count_query.where(filt)
    if start_at is not None:
        query = query.where(DlpAlert.scanned_at >= start_at)
        count_query = count_query.where(DlpAlert.scanned_at >= start_at)
    if end_at is not None:
        query = query.where(DlpAlert.scanned_at < end_at)
        count_query = count_query.where(DlpAlert.scanned_at < end_at)

    total = (await db.execute(count_query)).scalar() or 0
    result = await db.execute(
        query.order_by(DlpAlert.scanned_at.desc()).offset(skip).limit(limit)
    )
    return list(result.scalars().all()), total


# ---------------------------------------------------------------------------
# Web search audit log
# ---------------------------------------------------------------------------

WEB_SEARCH_STATUSES = ("success", "error", "blocked")
# Pre-send DLP screening outcomes (None = screening was off for that call).
WEB_SEARCH_DLP_ACTIONS = ("none", "redacted", "blocked")


async def search_web_search_logs(
    db: AsyncSession,
    *,
    provider: Optional[str] = None,
    status: Optional[str] = None,
    source: Optional[str] = None,
    http_status: Optional[int] = None,
    dlp_action: Optional[str] = None,
    user_id: Optional[int] = None,
    search_text: Optional[str] = None,
    search_uuid: Optional[str] = None,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    skip: int = 0,
    limit: int = 50,
) -> Tuple[List[WebSearchLog], int]:
    """Filtered, newest-first page of web-search audit rows, plus the total.

    ``search_text`` matches the query, the request URL and the error message —
    deliberately NOT response_body: that column is MEDIUMTEXT and a LIKE over
    it would table-scan megabytes per row. The body is there to be read on one
    row, not searched across all of them.
    """
    query = select(WebSearchLog).options(
        selectinload(WebSearchLog.user),
        # so the row can deep-link to the triggering request's audit entry
        selectinload(WebSearchLog.request),
    )
    count_query = select(func.count(WebSearchLog.id))

    conditions = []
    # Truthiness, not `is not None`: the filter form submits "" for its "All"
    # options and an equality test against "" matches no row.
    if provider:
        conditions.append(WebSearchLog.provider == provider)
    if status:
        conditions.append(WebSearchLog.status == status)
    if source:
        conditions.append(WebSearchLog.source == source)
    if http_status is not None:
        conditions.append(WebSearchLog.http_status == http_status)
    if dlp_action:
        conditions.append(WebSearchLog.dlp_action == dlp_action)
    if user_id is not None:
        conditions.append(WebSearchLog.user_id == user_id)
    if search_uuid:
        conditions.append(WebSearchLog.search_uuid == search_uuid)
    if start_date is not None:
        conditions.append(WebSearchLog.created_at >= start_date)
    if end_date is not None:
        conditions.append(WebSearchLog.created_at < end_date)
    if search_text:
        like_pat = f"%{search_text}%"
        conditions.append(
            or_(
                WebSearchLog.query.ilike(like_pat),
                WebSearchLog.request_url.ilike(like_pat),
                WebSearchLog.error_message.ilike(like_pat),
            )
        )

    for cond in conditions:
        query = query.where(cond)
        count_query = count_query.where(cond)

    total = (await db.execute(count_query)).scalar() or 0
    result = await db.execute(
        query.order_by(WebSearchLog.created_at.desc(), WebSearchLog.id.desc())
        .offset(max(0, skip))
        .limit(limit)
    )
    return list(result.scalars().all()), total


async def get_web_search_log_by_uuid(
    db: AsyncSession, search_uuid: str
) -> Optional[WebSearchLog]:
    """One web-search audit row by its public uuid (for the detail view)."""
    result = await db.execute(
        select(WebSearchLog)
        .options(
            selectinload(WebSearchLog.user),
            selectinload(WebSearchLog.request),
        )
        .where(WebSearchLog.search_uuid == search_uuid)
    )
    return result.scalar_one_or_none()


async def get_web_search_stats(db: AsyncSession, hours: int = 24) -> dict:
    """Headline counts for the audit page: volume, failures, providers."""
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    total = (
        await db.execute(select(func.count(WebSearchLog.id)))
    ).scalar() or 0
    recent = (
        await db.execute(
            select(func.count(WebSearchLog.id)).where(WebSearchLog.created_at >= since)
        )
    ).scalar() or 0
    errors = (
        await db.execute(
            select(func.count(WebSearchLog.id)).where(
                WebSearchLog.created_at >= since, WebSearchLog.status == "error"
            )
        )
    ).scalar() or 0
    by_provider_rows = (
        await db.execute(
            select(WebSearchLog.provider, func.count(WebSearchLog.id))
            .where(WebSearchLog.created_at >= since)
            .group_by(WebSearchLog.provider)
        )
    ).all()
    avg_latency = (
        await db.execute(
            select(func.avg(WebSearchLog.latency_ms)).where(
                WebSearchLog.created_at >= since,
                WebSearchLog.status == "success",
            )
        )
    ).scalar()
    return {
        "total": total,
        "recent": recent,
        "errors": errors,
        "window_hours": hours,
        "by_provider": {p: n for p, n in by_provider_rows},
        "avg_latency_ms": int(avg_latency) if avg_latency is not None else None,
    }


async def distinct_web_search_values(db: AsyncSession) -> dict:
    """Distinct providers / sources / HTTP codes present, for the filter menus.

    Built from the data rather than the enum so a provider that was removed
    from the code still appears while its history is on file.
    """
    providers = [
        p for (p,) in (
            await db.execute(select(WebSearchLog.provider).distinct().order_by(WebSearchLog.provider))
        ).all() if p
    ]
    sources = [
        v for (v,) in (
            await db.execute(select(WebSearchLog.source).distinct().order_by(WebSearchLog.source))
        ).all() if v
    ]
    codes = [
        c for (c,) in (
            await db.execute(
                select(WebSearchLog.http_status).distinct().order_by(WebSearchLog.http_status)
            )
        ).all() if c is not None
    ]
    dlp_actions = [
        a for (a,) in (
            await db.execute(
                select(WebSearchLog.dlp_action).distinct().order_by(WebSearchLog.dlp_action)
            )
        ).all() if a
    ]
    return {
        "providers": providers, "sources": sources, "http_statuses": codes,
        "dlp_actions": dlp_actions,
    }


async def get_dlp_alert_by_id(db: AsyncSession, alert_id: int) -> Optional[DlpAlert]:
    """Get a single DLP alert by ID."""
    result = await db.execute(
        select(DlpAlert)
        .options(selectinload(DlpAlert.user), selectinload(DlpAlert.acknowledger))
        .where(DlpAlert.id == alert_id)
    )
    return result.scalar_one_or_none()


async def acknowledge_dlp_alert(
    db: AsyncSession, alert_id: int, user_id: int
) -> Optional[DlpAlert]:
    """Acknowledge a DLP alert."""
    alert = await get_dlp_alert_by_id(db, alert_id)
    if alert is None:
        return None
    alert.acknowledged = True
    alert.acknowledged_by = user_id
    alert.acknowledged_at = datetime.now(timezone.utc)
    await db.flush()
    return alert


async def get_dlp_stats(db: AsyncSession, hours: int = 24) -> dict:
    """Get DLP statistics for the last N hours."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)

    # Total alerts
    total = (await db.execute(
        select(func.count(DlpAlert.id)).where(DlpAlert.scanned_at >= cutoff)
    )).scalar() or 0

    # By severity
    sev_rows = (await db.execute(
        select(DlpAlert.severity, func.count(DlpAlert.id))
        .where(DlpAlert.scanned_at >= cutoff)
        .group_by(DlpAlert.severity)
    )).all()
    by_severity = {row[0]: row[1] for row in sev_rows}

    # By scanner
    scan_rows = (await db.execute(
        select(DlpAlert.scanner, func.count(DlpAlert.id))
        .where(DlpAlert.scanned_at >= cutoff)
        .group_by(DlpAlert.scanner)
    )).all()
    by_scanner = {row[0]: row[1] for row in scan_rows}

    # Average latency
    avg_lat = (await db.execute(
        select(func.avg(DlpAlert.scan_latency_ms))
        .where(DlpAlert.scanned_at >= cutoff)
    )).scalar()

    # Unacknowledged count
    unack = (await db.execute(
        select(func.count(DlpAlert.id))
        .where(DlpAlert.scanned_at >= cutoff)
        .where(DlpAlert.acknowledged == False)
    )).scalar() or 0

    return {
        "total": total,
        "by_severity": by_severity,
        "by_scanner": by_scanner,
        "avg_latency_ms": round(avg_lat, 1) if avg_lat else 0,
        "unacknowledged": unack,
        "hours": hours,
    }


# ---------------------------------------------------------------------------
# Model Aliases
# ---------------------------------------------------------------------------

async def get_all_model_aliases(db: AsyncSession) -> List[ModelAlias]:
    """Return all model aliases ordered by name."""
    result = await db.execute(
        select(ModelAlias).order_by(ModelAlias.alias_name)
    )
    return list(result.scalars().all())


async def get_model_alias_map(db: AsyncSession) -> Dict[str, str]:
    """Return {alias_name: target_model} dict for cache loading."""
    result = await db.execute(
        select(ModelAlias.alias_name, ModelAlias.target_model)
    )
    return {row.alias_name: row.target_model for row in result.all()}


async def create_model_alias(
    db: AsyncSession,
    alias_name: str,
    target_model: str,
    description: Optional[str] = None,
) -> ModelAlias:
    """Create a new model alias. Raises ValueError on conflict."""
    alias = ModelAlias(
        alias_name=alias_name,
        target_model=target_model,
        description=description,
    )
    db.add(alias)
    await db.commit()
    await db.refresh(alias)
    return alias


async def update_model_alias(
    db: AsyncSession,
    alias_id: int,
    target_model: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[ModelAlias]:
    """Update an existing alias. Returns None if not found."""
    result = await db.execute(
        select(ModelAlias).where(ModelAlias.id == alias_id)
    )
    alias = result.scalar_one_or_none()
    if not alias:
        return None
    if target_model is not None:
        alias.target_model = target_model
    if description is not None:
        alias.description = description
    await db.commit()
    await db.refresh(alias)
    return alias


async def delete_model_alias(db: AsyncSession, alias_id: int) -> bool:
    """Delete a model alias by ID. Returns True if deleted."""
    result = await db.execute(
        select(ModelAlias).where(ModelAlias.id == alias_id)
    )
    alias = result.scalar_one_or_none()
    if not alias:
        return False
    await db.delete(alias)
    await db.commit()
    return True


# Stored Responses CRUD (OpenAI Responses API store=true / previous_response_id)

async def create_stored_response(
    db: AsyncSession,
    response_id: str,
    user_id: int,
    api_key_id: int,
    model: str,
    status: StoredResponseStatus,
    previous_response_id: Optional[str] = None,
    input_items: Optional[list] = None,
    output_items: Optional[list] = None,
    instructions: Optional[str] = None,
    parameters: Optional[dict] = None,
    usage: Optional[dict] = None,
    error: Optional[dict] = None,
    offloaded_images: Optional[dict] = None,
    request_id: Optional[int] = None,
) -> StoredResponse:
    """Create a stored response record. Caller commits."""
    stored = StoredResponse(
        response_id=response_id,
        user_id=user_id,
        api_key_id=api_key_id,
        model=model,
        status=status,
        previous_response_id=previous_response_id,
        input_items=input_items,
        output_items=output_items,
        instructions=instructions,
        parameters=parameters,
        usage=usage,
        error=error,
        offloaded_images=offloaded_images,
        request_id=request_id,
    )
    db.add(stored)
    await db.flush()
    return stored


async def get_stored_response(
    db: AsyncSession, response_id: str, user_id: int
) -> Optional[StoredResponse]:
    """Get a stored response by public id, scoped to its owner."""
    result = await db.execute(
        select(StoredResponse).where(
            and_(
                StoredResponse.response_id == response_id,
                StoredResponse.user_id == user_id,
            )
        )
    )
    return result.scalar_one_or_none()


async def delete_stored_response(
    db: AsyncSession, response_id: str, user_id: int
) -> Optional[StoredResponse]:
    """Delete a stored response (owner-scoped).

    Returns the deleted row (detached; offloaded_images still readable
    so the caller can remove artifact files), or None if not found.
    """
    stored = await get_stored_response(db, response_id, user_id)
    if not stored:
        return None
    await db.delete(stored)
    await db.flush()
    return stored


async def get_stored_response_chain(
    db: AsyncSession,
    response_id: str,
    user_id: int,
    max_depth: int = 20,
) -> List[StoredResponse]:
    """Walk previous_response_id links and return the chain root->leaf.

    Raises ValueError on a missing link, a cycle, or depth overflow —
    all of which surface to the API as previous_response_not_found /
    invalid_request errors.
    """
    chain: List[StoredResponse] = []
    seen: set = set()
    current: Optional[str] = response_id

    while current:
        if current in seen:
            raise ValueError(f"previous_response_id chain contains a cycle at '{current}'")
        if len(chain) >= max_depth:
            raise ValueError(
                f"previous_response_id chain exceeds maximum depth of {max_depth}"
            )
        seen.add(current)
        stored = await get_stored_response(db, current, user_id)
        if not stored:
            raise ValueError(f"Previous response with id '{current}' not found.")
        chain.append(stored)
        current = stored.previous_response_id

    chain.reverse()  # root first
    return chain


async def count_stored_responses_for_user(db: AsyncSession, user_id: int) -> int:
    """Count stored responses owned by a user (for per-user caps)."""
    result = await db.execute(
        select(func.count(StoredResponse.id)).where(StoredResponse.user_id == user_id)
    )
    return int(result.scalar() or 0)


async def get_oldest_stored_responses_for_user(
    db: AsyncSession, user_id: int, limit: int
) -> List[StoredResponse]:
    """Oldest stored responses for a user (eviction candidates)."""
    result = await db.execute(
        select(StoredResponse)
        .where(StoredResponse.user_id == user_id)
        .order_by(StoredResponse.created_at.asc(), StoredResponse.id.asc())
        .limit(limit)
    )
    return list(result.scalars().all())


# Conversations CRUD (OpenAI Conversations API)

async def create_conversation(
    db: AsyncSession,
    user_id: int,
    api_key_id: int,
    metadata: Optional[dict] = None,
) -> Conversation:
    """Create a conversation. Caller commits."""
    conversation = Conversation(
        user_id=user_id, api_key_id=api_key_id, meta=metadata,
    )
    db.add(conversation)
    await db.flush()
    return conversation


async def get_conversation(
    db: AsyncSession, conversation_id: str, user_id: int
) -> Optional[Conversation]:
    """Get a conversation by public id, scoped to its owner."""
    result = await db.execute(
        select(Conversation).where(
            and_(
                Conversation.conversation_id == conversation_id,
                Conversation.user_id == user_id,
            )
        )
    )
    return result.scalar_one_or_none()


async def count_conversations_for_user(db: AsyncSession, user_id: int) -> int:
    result = await db.execute(
        select(func.count(Conversation.id)).where(Conversation.user_id == user_id)
    )
    return int(result.scalar() or 0)


async def touch_conversation(db: AsyncSession, conversation: Conversation) -> None:
    """Bump updated_at (item appends don't modify the conversation row,
    but retention sweeps by updated_at)."""
    conversation.updated_at = datetime.now(timezone.utc)
    await db.flush()


async def add_conversation_items(
    db: AsyncSession,
    conversation: Conversation,
    items: List[dict],
    offload_maps: Optional[List[Optional[dict]]] = None,
) -> List[ConversationItem]:
    """Append pre-stamped items to a conversation. Caller commits."""
    rows = []
    for i, item in enumerate(items):
        row = ConversationItem(
            conversation_pk=conversation.id,
            item_id=item["id"],
            item=item,
            offloaded_images=(offload_maps[i] if offload_maps else None),
        )
        db.add(row)
        rows.append(row)
    await touch_conversation(db, conversation)
    return rows


async def get_conversation_items(
    db: AsyncSession, conversation_pk: int
) -> List[ConversationItem]:
    """All items of a conversation in append order."""
    result = await db.execute(
        select(ConversationItem)
        .where(ConversationItem.conversation_pk == conversation_pk)
        .order_by(ConversationItem.id.asc())
    )
    return list(result.scalars().all())


async def count_conversation_items(db: AsyncSession, conversation_pk: int) -> int:
    result = await db.execute(
        select(func.count(ConversationItem.id)).where(
            ConversationItem.conversation_pk == conversation_pk
        )
    )
    return int(result.scalar() or 0)


async def get_conversation_item(
    db: AsyncSession, conversation_pk: int, item_id: str
) -> Optional[ConversationItem]:
    result = await db.execute(
        select(ConversationItem).where(
            and_(
                ConversationItem.conversation_pk == conversation_pk,
                ConversationItem.item_id == item_id,
            )
        )
    )
    return result.scalar_one_or_none()


async def delete_conversation_item(
    db: AsyncSession, conversation_pk: int, item_id: str
) -> Optional[ConversationItem]:
    row = await get_conversation_item(db, conversation_pk, item_id)
    if not row:
        return None
    await db.delete(row)
    await db.flush()
    return row


async def delete_conversation(
    db: AsyncSession, conversation_id: str, user_id: int
) -> Optional[Conversation]:
    """Delete a conversation and all its items (owner-scoped).

    Returns the detached conversation row, or None if not found.
    """
    conversation = await get_conversation(db, conversation_id, user_id)
    if not conversation:
        return None
    await db.execute(
        delete(ConversationItem).where(
            ConversationItem.conversation_pk == conversation.id
        )
    )
    await db.delete(conversation)
    await db.flush()
    return conversation


# ============================================================
# Video generation (see docs/video-generation-plan.md)
# v1: text-to-video, single generated shot per job. Callers commit.
# ============================================================
async def create_video_project(
    db: AsyncSession,
    *,
    user_id: int,
    model: str,
    size: str,
    fps: int = 24,
    quality: str = "standard",
    title: Optional[str] = None,
    style_prompt: Optional[str] = None,
    base_seed: Optional[int] = None,
    storyboard: Optional[dict] = None,
) -> VideoProject:
    """Create a project. v1 always makes a one-shot project. Caller commits."""
    project = VideoProject(
        user_id=user_id,
        model=model,
        size=size,
        fps=fps,
        quality=quality,
        title=title,
        style_prompt=style_prompt,
        base_seed=base_seed,
        storyboard=storyboard,
    )
    db.add(project)
    await db.flush()
    return project


async def create_video_job(
    db: AsyncSession,
    *,
    job_uuid: str,
    project_id: int,
    user_id: int,
    api_key_id: Optional[int] = None,
    request_id: Optional[int] = None,
    shots_total: int = 1,
    expires_at: Optional[datetime] = None,
    callback_url: Optional[str] = None,
) -> VideoJob:
    """Create a queued video job. Caller commits."""
    job = VideoJob(
        job_uuid=job_uuid,
        project_id=project_id,
        user_id=user_id,
        api_key_id=api_key_id,
        request_id=request_id,
        status=VideoJobStatus.QUEUED,
        shots_total=shots_total,
        expires_at=expires_at,
        callback_url=callback_url,
    )
    db.add(job)
    await db.flush()
    return job


async def create_video_shot(
    db: AsyncSession,
    *,
    job_id: int,
    shot_index: int,
    seconds: float,
    prompt: Optional[str] = None,
    num_frames: Optional[int] = None,
    seed: Optional[int] = None,
    shot_type: VideoShotType = VideoShotType.GENERATED,
    transition: VideoTransition = VideoTransition.CUT,
    first_frame_asset_id: Optional[int] = None,
    last_frame_asset_id: Optional[int] = None,
) -> VideoShot:
    """Create a shot row. Caller commits."""
    shot = VideoShot(
        job_id=job_id,
        shot_index=shot_index,
        shot_type=shot_type,
        prompt=prompt,
        seconds=seconds,
        num_frames=num_frames,
        seed=seed,
        transition=transition,
        first_frame_asset_id=first_frame_asset_id,
        last_frame_asset_id=last_frame_asset_id,
        status=VideoShotStatus.PENDING,
    )
    db.add(shot)
    await db.flush()
    return shot


async def get_video_job_by_uuid(
    db: AsyncSession, job_uuid: str, user_id: Optional[int] = None
) -> Optional[VideoJob]:
    """Get a job by its public uuid, optionally scoped to its owner.

    When user_id is provided, a job owned by someone else returns None so the
    endpoint can 404 (never 403 — no existence leak across users).
    """
    conditions = [VideoJob.job_uuid == job_uuid]
    if user_id is not None:
        conditions.append(VideoJob.user_id == user_id)
    result = await db.execute(select(VideoJob).where(and_(*conditions)))
    return result.scalar_one_or_none()


async def list_video_jobs(
    db: AsyncSession,
    user_id: int,
    *,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[VideoJob], int]:
    """List a user's jobs (newest first) plus the total count for pagination."""
    conditions = [VideoJob.user_id == user_id]
    if status:
        conditions.append(VideoJob.status == status)
    where = and_(*conditions)

    total = int(
        (await db.execute(select(func.count(VideoJob.id)).where(where))).scalar() or 0
    )
    result = await db.execute(
        select(VideoJob)
        .where(where)
        .order_by(VideoJob.created_at.desc())
        .limit(min(limit, 50))
        .offset(offset)
    )
    return list(result.scalars().all()), total


async def request_cancel_video_job(db: AsyncSession, job: VideoJob) -> None:
    """Flag a job for cancellation; the runner propagates to the worker.

    If the job is still queued (never claimed), cancel it outright. Caller commits.
    """
    job.cancel_requested = True
    if job.status == VideoJobStatus.QUEUED:
        # Never started — cancel outright and refund the reservation.
        job.status = VideoJobStatus.CANCELLED
        job.completed_at = datetime.now(timezone.utc)
        if job.token_equivalent:
            await refund_video_tokens(db, job.user_id, job.token_equivalent)
    await db.flush()


async def count_active_video_jobs_for_user(db: AsyncSession, user_id: int) -> int:
    """Count a user's in-flight jobs (queued/planning/rendering/assembling) —
    the fairness lever on a one-render-at-a-time GPU."""
    active = [
        VideoJobStatus.QUEUED,
        VideoJobStatus.PLANNING,
        VideoJobStatus.RENDERING,
        VideoJobStatus.ASSEMBLING,
    ]
    result = await db.execute(
        select(func.count(VideoJob.id)).where(
            and_(VideoJob.user_id == user_id, VideoJob.status.in_(active))
        )
    )
    return int(result.scalar() or 0)


# --- Video runner CRUD (claim / re-adopt / state transitions) -------------
async def claim_next_video_job(
    db: AsyncSession, worker_id: str, models: Optional[List[str]] = None,
) -> Optional[VideoJob]:
    """Atomically claim the highest-priority queued job (race-safe across
    workers via SELECT ... FOR UPDATE SKIP LOCKED). Returns the claimed job
    (now RENDERING) or None if the queue is empty. Commits.

    With `models`, only jobs for those models are eligible: a job whose model
    has no healthy backend stays queued without blocking the jobs behind it."""
    if models is not None and not models:
        return None
    query = select(VideoJob.id).where(VideoJob.status == VideoJobStatus.QUEUED)
    if models is not None:
        query = query.where(
            VideoJob.project_id.in_(select(VideoProject.id).where(VideoProject.model.in_(list(models))))
        )
    candidate = (
        await db.execute(
            query.order_by(VideoJob.priority.desc(), VideoJob.id.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
    ).scalar_one_or_none()
    if candidate is None:
        return None
    await db.execute(
        update(VideoJob)
        .where(VideoJob.id == candidate)
        .values(
            status=VideoJobStatus.RENDERING,
            claimed_by=worker_id,
            started_at=func.now(),
            heartbeat_at=func.now(),
        )
    )
    await db.commit()
    return (
        await db.execute(select(VideoJob).where(VideoJob.id == candidate))
    ).scalar_one_or_none()


async def readopt_stale_video_jobs(db: AsyncSession, threshold_seconds: int) -> int:
    """Requeue jobs stuck in RENDERING whose heartbeat is older than the
    threshold (a gateway crashed mid-render). Returns how many were requeued.
    Commits. v1 requeues; later phases re-poll the worker by backend_job_id."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=threshold_seconds)
    result = await db.execute(
        update(VideoJob)
        .where(
            and_(
                VideoJob.status == VideoJobStatus.RENDERING,
                VideoJob.heartbeat_at.is_not(None),
                VideoJob.heartbeat_at < cutoff,
            )
        )
        .values(status=VideoJobStatus.QUEUED, claimed_by=None)
    )
    await db.commit()
    return result.rowcount or 0


async def get_video_shots(db: AsyncSession, job_id: int) -> list[VideoShot]:
    """Shots for a job, ordered by index."""
    result = await db.execute(
        select(VideoShot).where(VideoShot.job_id == job_id).order_by(VideoShot.shot_index.asc())
    )
    return list(result.scalars().all())


async def update_video_job_progress(
    db: AsyncSession, job: VideoJob, progress: float, *, heartbeat: bool = True
) -> None:
    """Update job progress and (by default) bump the heartbeat. Commits."""
    job.progress = progress
    if heartbeat:
        job.heartbeat_at = datetime.now(timezone.utc)
    await db.commit()


async def complete_video_job(
    db: AsyncSession,
    job: VideoJob,
    *,
    output_asset_id: int,
    duration_seconds: Optional[float] = None,
    gpu_seconds: int = 0,
    token_equivalent: Optional[int] = None,
) -> None:
    """Mark a job COMPLETED with its output and accounting. Commits."""
    job.status = VideoJobStatus.COMPLETED
    job.progress = 100.0
    job.completed_at = datetime.now(timezone.utc)
    job.output_asset_id = output_asset_id
    job.duration_seconds = duration_seconds
    job.gpu_seconds = gpu_seconds
    job.token_equivalent = token_equivalent
    await db.commit()


async def fail_video_job(
    db: AsyncSession, job: VideoJob, *, error_code: str, error_message: str
) -> None:
    """Mark a job FAILED and refund its reserved quota. Commits."""
    job.status = VideoJobStatus.FAILED
    job.completed_at = datetime.now(timezone.utc)
    job.error_code = error_code
    job.error_message = error_message[:1000] if error_message else error_message
    if job.token_equivalent:
        await refund_video_tokens(db, job.user_id, job.token_equivalent)
    await db.commit()


async def update_video_shot(db: AsyncSession, shot: VideoShot, **fields) -> None:
    """Set arbitrary fields on a shot (status, backend_id, backend_job_id,
    output_asset_id, render_ms, attempts, error_message). Commits."""
    for key, value in fields.items():
        setattr(shot, key, value)
    await db.commit()


async def create_video_asset(
    db: AsyncSession,
    *,
    user_id: int,
    kind: VideoAssetKind,
    storage_path: str,
    content_type: str,
    sha256: str,
    project_id: Optional[int] = None,
    size_bytes: Optional[int] = None,
    duration_ms: Optional[int] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    poster_path: Optional[str] = None,
) -> VideoAsset:
    """Create a video asset row. Caller commits."""
    asset = VideoAsset(
        user_id=user_id,
        project_id=project_id,
        kind=kind,
        storage_path=storage_path,
        content_type=content_type,
        sha256=sha256,
        size_bytes=size_bytes,
        duration_ms=duration_ms,
        width=width,
        height=height,
        poster_path=poster_path,
    )
    db.add(asset)
    await db.flush()
    return asset


async def get_video_project(db: AsyncSession, project_id: int) -> Optional[VideoProject]:
    result = await db.execute(select(VideoProject).where(VideoProject.id == project_id))
    return result.scalar_one_or_none()


async def get_video_job_by_id(db: AsyncSession, job_id: int) -> Optional[VideoJob]:
    result = await db.execute(select(VideoJob).where(VideoJob.id == job_id))
    return result.scalar_one_or_none()


async def get_video_shot_by_id(db: AsyncSession, shot_id: int) -> Optional[VideoShot]:
    result = await db.execute(select(VideoShot).where(VideoShot.id == shot_id))
    return result.scalar_one_or_none()


async def get_video_asset(db: AsyncSession, asset_id: int) -> Optional[VideoAsset]:
    result = await db.execute(select(VideoAsset).where(VideoAsset.id == asset_id))
    return result.scalar_one_or_none()


async def get_user_image(
    db: AsyncSession, image_id: int, user_id: int
) -> Optional[UserImage]:
    """Fetch a gallery image scoped to its owner (ownership-checked lookup)."""
    result = await db.execute(
        select(UserImage).where(UserImage.id == image_id, UserImage.user_id == user_id)
    )
    return result.scalar_one_or_none()


async def get_video_queue_position(db: AsyncSession, job: VideoJob) -> tuple[int, int]:
    """Return (position, queue_depth) for a video job.

    queue_depth = total jobs waiting (QUEUED) across all users.
    position    = 1-based place in processing order for THIS job when QUEUED
                  (jobs ahead + 1); 0 if the job isn't queued. Processing order
                  matches the claim query: active jobs first, then QUEUED by
                  priority DESC, id ASC.
    """
    active = [VideoJobStatus.PLANNING, VideoJobStatus.RENDERING, VideoJobStatus.ASSEMBLING]
    depth = int(
        (await db.execute(
            select(func.count(VideoJob.id)).where(VideoJob.status == VideoJobStatus.QUEUED)
        )).scalar() or 0
    )
    if job.status != VideoJobStatus.QUEUED:
        return (0, depth)
    ahead_active = int(
        (await db.execute(
            select(func.count(VideoJob.id)).where(VideoJob.status.in_(active))
        )).scalar() or 0
    )
    ahead_queued = int(
        (await db.execute(
            select(func.count(VideoJob.id)).where(
                and_(
                    VideoJob.status == VideoJobStatus.QUEUED,
                    or_(
                        VideoJob.priority > job.priority,
                        and_(VideoJob.priority == job.priority, VideoJob.id < job.id),
                    ),
                )
            )
        )).scalar() or 0
    )
    return (ahead_active + ahead_queued + 1, depth)


async def list_stale_rendering_video_jobs(
    db: AsyncSession, threshold_seconds: int
) -> list[dict]:
    """Snapshots of RENDERING jobs whose heartbeat is stale (the runner that
    owned them is gone) — the reconcile loop re-polls the worker for ground
    truth. Each snapshot carries enough to finalize, resume, or requeue."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=threshold_seconds)
    result = await db.execute(
        select(VideoJob)
        .where(
            and_(
                VideoJob.status == VideoJobStatus.RENDERING,
                or_(VideoJob.heartbeat_at.is_(None), VideoJob.heartbeat_at < cutoff),
            )
        )
        .order_by(VideoJob.id.asc())
    )
    jobs = result.scalars().all()
    out: list[dict] = []
    for job in jobs:
        proj = await get_video_project(db, job.project_id)
        shots = await get_video_shots(db, job.id)
        shot = shots[0] if shots else None
        out.append({
            "id": job.id,
            "job_uuid": job.job_uuid,
            "user_id": job.user_id,
            "project_id": job.project_id,
            "model": proj.model if proj else None,
            "seconds": shot.seconds if shot else None,
            "shot_id": shot.id if shot else None,
            "attempts": shot.attempts if shot else 0,
            "token_equivalent": job.token_equivalent,
            "backend_id": shot.backend_id if shot else None,
            "backend_job_id": shot.backend_job_id if shot else None,
            "started_at": _ensure_aware(job.started_at),
        })
    return out


async def readopt_video_job(
    db: AsyncSession, job_id: int, worker_id: str, threshold_seconds: int
) -> bool:
    """Atomically claim a stale RENDERING job for `worker_id` (fresh heartbeat),
    but only if it's still RENDERING and still stale — so two runners can't
    reconcile the same job. Returns True if this caller won the claim."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=threshold_seconds)
    result = await db.execute(
        update(VideoJob)
        .where(
            and_(
                VideoJob.id == job_id,
                VideoJob.status == VideoJobStatus.RENDERING,
                or_(VideoJob.heartbeat_at.is_(None), VideoJob.heartbeat_at < cutoff),
            )
        )
        .values(claimed_by=worker_id, heartbeat_at=datetime.now(timezone.utc))
    )
    await db.commit()
    return (result.rowcount or 0) > 0


async def get_backend_snapshot(db: AsyncSession, backend_id: int) -> Optional[dict]:
    """URL/health/api_key of a backend by id (reconcile polls the worker directly)."""
    b = await db.get(Backend, backend_id)
    if not b:
        return None
    return {
        "id": b.id,
        "url": b.url,
        "healthy": b.status == BackendStatus.HEALTHY,
        "api_key": b.api_key,
    }


async def get_recent_render_ratio(
    db: AsyncSession, model: Optional[str] = None, sample: int = 5, default: float = 6.0,
) -> float:
    """Render seconds per output second, averaged over recent completed jobs, so
    ETA scales with clip length (a 90 s clip ≫ a 5 s clip). With `model`, only
    that model's jobs count: models render at different speeds. The sample is
    small so a speed-up (e.g. weights kept resident) shows within a few jobs.
    Falls back to `default` (~6×, from Phase-0 measurement) with no history."""
    conditions = [
        VideoJob.status == VideoJobStatus.COMPLETED,
        VideoJob.gpu_seconds.is_not(None),
        VideoJob.duration_seconds.is_not(None),
        VideoJob.duration_seconds > 0,
    ]
    query = select(VideoJob.gpu_seconds, VideoJob.duration_seconds)
    if model:
        query = query.join(VideoProject, VideoProject.id == VideoJob.project_id)
        conditions.append(VideoProject.model == model)
    result = await db.execute(
        query.where(and_(*conditions)).order_by(VideoJob.id.desc()).limit(sample)
    )
    ratios = [g / d for g, d in result.all() if g and d]
    return (sum(ratios) / len(ratios)) if ratios else default


async def get_active_video_queue(db: AsyncSession) -> list[dict]:
    """All non-terminal jobs across users, in processing order (active first,
    then QUEUED by priority DESC / id ASC) — the shared render queue. Fields are
    non-identifying except user_id (the caller flags its own)."""
    active = [
        VideoJobStatus.PLANNING, VideoJobStatus.RENDERING, VideoJobStatus.ASSEMBLING,
    ]
    result = await db.execute(
        select(VideoJob)
        .where(VideoJob.status.in_(active + [VideoJobStatus.QUEUED]))
        .order_by(
            case((VideoJob.status == VideoJobStatus.QUEUED, 1), else_=0).asc(),
            VideoJob.priority.desc(),
            VideoJob.id.asc(),
        )
    )
    jobs = result.scalars().all()
    out: list[dict] = []
    for job in jobs:
        proj = await get_video_project(db, job.project_id)
        shots = await get_video_shots(db, job.id)
        shot = shots[0] if shots else None
        out.append({
            "id": job.id,
            "job_uuid": job.job_uuid,
            "user_id": job.user_id,
            "status": _EXTERNAL_VIDEO_STATUS.get(job.status, "queued"),
            "progress": float(job.progress or 0.0),
            "seconds": float(shot.seconds) if shot and shot.seconds is not None else None,
            "quality": getattr(proj.quality, "value", proj.quality) if proj else None,
            "size": proj.size if proj else None,
            "model": proj.model if proj else None,
            "created_at": _unix_or_none(job.created_at),
            "started_at": _unix_or_none(job.started_at),
        })
    return out


# Job status as exposed to clients (mirrors video_api._EXTERNAL_STATUS; kept here
# so crud can label queue rows without importing the api layer).
_EXTERNAL_VIDEO_STATUS = {
    VideoJobStatus.QUEUED: "queued",
    VideoJobStatus.PLANNING: "in_progress",
    VideoJobStatus.RENDERING: "in_progress",
    VideoJobStatus.ASSEMBLING: "in_progress",
    VideoJobStatus.COMPLETED: "completed",
    VideoJobStatus.FAILED: "failed",
    VideoJobStatus.CANCELLED: "cancelled",
}


def _unix_or_none(dt) -> Optional[int]:
    dt = _ensure_aware(dt)
    return int(dt.timestamp()) if dt else None


async def get_user_video_storage_bytes(db: AsyncSession, user_id: int) -> int:
    """Total on-disk bytes a user's video assets occupy — outputs (FINAL/
    shot_output), reference images, everything under their video storage dir.
    This backs the per-user storage cap (vid.user_storage_cap_gb)."""
    result = await db.execute(
        select(func.coalesce(func.sum(VideoAsset.size_bytes), 0)).where(
            VideoAsset.user_id == user_id
        )
    )
    return int(result.scalar() or 0)


# --- Video quota reservation (mirrors _check_quota's DB-tokens model) ------
async def compute_video_token_cost(
    db: AsyncSession, *, seconds: float, quality: str, size: str
) -> int:
    """Token-equivalent cost of a render: per-second rate x quality x resolution
    multipliers (all app_config, admin-tunable)."""
    per_sec = await get_config_json(db, "vid.token_cost_per_second", 2000)
    q_mults = await get_config_json(
        db, "vid.quality_multipliers", {"draft": 0.5, "standard": 1.0, "final": 2.0}
    )
    r_mults = await get_config_json(db, "vid.resolution_multipliers", {})
    q = q_mults.get(quality, 1.0) if isinstance(q_mults, dict) else 1.0
    r = r_mults.get(size, 1.0) if isinstance(r_mults, dict) else 1.0
    return int(float(seconds) * float(per_sec) * float(q) * float(r))


async def reserve_video_tokens(db: AsyncSession, user: User, cost: int) -> bool:
    """Reserve `cost` tokens if the user's group budget allows. Returns False
    (reject) if it would exceed budget. Charges immediately (a reservation), so
    concurrent submissions can't each spend the same balance. Caller commits and
    then calls incr_quota_redis(user.id, cost)."""
    await reset_quota_if_needed(db, user.id)
    quota = await get_user_quota(db, user.id)
    budget = effective_token_budget(user, quota)
    used = quota.tokens_used if quota else 0
    if budget > 0 and used + cost > budget:
        return False
    await update_quota_usage(db, user.id, cost)
    return True


async def refund_video_tokens(db: AsyncSession, user_id: int, amount: int) -> None:
    """Return a reservation to the user when a render fails or is cancelled
    (it was never actually consumed). Decrements DB counters (floored) and
    Redis. Caller commits."""
    if amount <= 0:
        return
    quota = await get_user_quota(db, user_id)
    if quota:
        quota.tokens_used = max(0, quota.tokens_used - amount)
        quota.lifetime_tokens_used = max(0, quota.lifetime_tokens_used - amount)
        await db.flush()
    await incr_quota_redis(user_id, -amount)


async def delete_video_job(db: AsyncSession, job: VideoJob) -> list[str]:
    """Delete a job and its one-shot project/shots/assets, returning the on-disk
    file paths to unlink (caller removes them after commit). Children first to
    respect FKs: shots -> job -> assets -> project."""
    paths: list[str] = []
    asset_ids: set[int] = set()
    if job.output_asset_id:
        asset_ids.add(job.output_asset_id)
    shots = await get_video_shots(db, job.id)
    for s in shots:
        for aid in (s.output_asset_id, s.first_frame_asset_id, s.last_frame_asset_id, s.source_asset_id):
            if aid:
                asset_ids.add(aid)
    # Only return on-disk paths that resolve under the video storage root; a
    # relocated/legacy path outside it is skipped (file orphaned, but the DB
    # rows + quota are still cleaned up below).
    from backend.app.core.pathsafe import PathEscapeError, resolve_under
    from backend.app.settings import get_settings
    video_root = get_settings().video_storage_path
    for aid in asset_ids:
        a = await get_video_asset(db, aid)
        if a and a.storage_path:
            try:
                paths.append(resolve_under(video_root, a.storage_path))
            except PathEscapeError:
                pass

    project_id = job.project_id
    job_id = job.id
    # Bulk DELETE in explicit FK-dependency order. (A single ORM flush emitted
    # the parent delete first — there is no relationship() to order it — so we
    # issue ordered statements: shots -> job -> assets -> project.)
    await db.execute(delete(VideoShot).where(VideoShot.job_id == job_id))
    await db.execute(delete(VideoJob).where(VideoJob.id == job_id))
    if asset_ids:
        await db.execute(delete(VideoAsset).where(VideoAsset.id.in_(asset_ids)))
    if project_id:
        await db.execute(delete(VideoProject).where(VideoProject.id == project_id))
    await db.commit()
    return paths


# ===========================================================================
# Image-to-mesh jobs (see docs/mesh-api.md, services/mesh_runner.py)
# ===========================================================================

MESH_ACTIVE_STATUSES = (MeshJobStatus.QUEUED, MeshJobStatus.RENDERING)
MESH_TERMINAL_STATUSES = (MeshJobStatus.COMPLETED, MeshJobStatus.FAILED, MeshJobStatus.CANCELLED)

# Job status as exposed to clients (the runner's RENDERING is "in_progress").
EXTERNAL_MESH_STATUS = {
    MeshJobStatus.QUEUED: "queued",
    MeshJobStatus.RENDERING: "in_progress",
    MeshJobStatus.COMPLETED: "completed",
    MeshJobStatus.FAILED: "failed",
    MeshJobStatus.CANCELLED: "cancelled",
}


async def create_mesh_job(db: AsyncSession, **fields) -> MeshJob:
    """Insert a QUEUED mesh job. Its audit request row goes to PROCESSING (the
    queued-request orphan sweeps would otherwise mark it failed); the job's
    end sets it to completed / failed / cancelled. Flushes; the caller commits."""
    job = MeshJob(status=MeshJobStatus.QUEUED, **fields)
    db.add(job)
    if fields.get("request_id"):
        await _set_mesh_request_status(db, fields["request_id"], RequestStatus.PROCESSING)
    await db.flush()
    return job


async def _set_mesh_request_status(
    db: AsyncSession, request_id: Optional[int], status: "RequestStatus", error_message: Optional[str] = None
) -> None:
    """Mirror a mesh job's state onto its audit request row."""
    if not request_id:
        return
    values: dict = {"status": status}
    if error_message:
        values["error_message"] = error_message[:1000]
    await db.execute(update(Request).where(Request.id == request_id).values(**values))


async def get_mesh_job_by_uuid(
    db: AsyncSession, job_uuid: str, user_id: Optional[int] = None
) -> Optional[MeshJob]:
    """A job by its public id; with ``user_id`` only that user's job."""
    conditions = [MeshJob.job_uuid == job_uuid]
    if user_id is not None:
        conditions.append(MeshJob.user_id == user_id)
    result = await db.execute(select(MeshJob).where(and_(*conditions)))
    return result.scalar_one_or_none()


async def get_mesh_job_by_id(db: AsyncSession, job_id: int) -> Optional[MeshJob]:
    return await db.get(MeshJob, job_id)


async def list_mesh_jobs(
    db: AsyncSession,
    user_id: int,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[MeshJob], int]:
    """A user's jobs, newest first, plus the total count (for paging).

    ``status`` filters on the EXTERNAL status word (queued, in_progress,
    completed, failed, cancelled)."""
    conditions = [MeshJob.user_id == user_id]
    if status:
        internal = [k for k, v in EXTERNAL_MESH_STATUS.items() if v == status]
        if not internal:
            return [], 0
        conditions.append(MeshJob.status.in_(internal))
    total = (
        await db.execute(select(func.count(MeshJob.id)).where(and_(*conditions)))
    ).scalar() or 0
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    result = await db.execute(
        select(MeshJob)
        .where(and_(*conditions))
        .order_by(MeshJob.id.desc())
        .limit(limit)
        .offset(offset)
    )
    return list(result.scalars().all()), int(total)


async def lock_user_for_mesh_submit(db: AsyncSession, user_id: int) -> None:
    """Row-lock the user for the rest of the transaction, so one user's
    concurrent submits run their in-flight count + quota reservation + insert
    one at a time (otherwise N parallel POSTs all see the same count). Other
    users are not blocked."""
    await db.execute(select(User.id).where(User.id == user_id).with_for_update())


async def count_active_mesh_jobs_for_user(db: AsyncSession, user_id: int) -> int:
    """A user's in-flight jobs (queued or rendering): the fairness lever."""
    result = await db.execute(
        select(func.count(MeshJob.id)).where(
            and_(MeshJob.user_id == user_id, MeshJob.status.in_(MESH_ACTIVE_STATUSES))
        )
    )
    return int(result.scalar() or 0)


async def get_user_mesh_storage_bytes(db: AsyncSession, user_id: int) -> int:
    """Bytes a user's mesh files occupy (inputs + GLBs + previews). Backs the
    per-user cap (mesh.user_storage_cap_gb)."""
    total = (
        MeshJob.input_size_bytes + MeshJob.output_size_bytes + MeshJob.preview_size_bytes
    )
    result = await db.execute(
        select(func.coalesce(func.sum(total), 0)).where(MeshJob.user_id == user_id)
    )
    return int(result.scalar() or 0)


async def compute_mesh_token_cost(db: AsyncSession, *, texture: bool) -> int:
    """Token-equivalent charged for one job (flat per job; admin-tunable)."""
    key = "mesh.token_cost_textured" if texture else "mesh.token_cost_untextured"
    default = 10000 if texture else 5000
    try:
        return max(0, int(await get_config_json(db, key, default)))
    except (TypeError, ValueError):
        return default


async def reserve_mesh_tokens(db: AsyncSession, user: User, cost: int) -> bool:
    """Reserve a job's cost against the user's budget (same model as video:
    charged up front, refunded on fail/cancel). Caller commits, then calls
    incr_quota_redis(user.id, cost)."""
    return await reserve_video_tokens(db, user, cost)


async def refund_mesh_tokens(db: AsyncSession, user_id: int, amount: int) -> None:
    """Return a reservation (failed or cancelled job) in the DB now; the Redis
    counter is decremented only after the caller's commit succeeds
    (apply_pending_quota_redis), so a failed commit never leaves Redis
    refunded while the job is still active. Caller commits."""
    if amount <= 0:
        return
    quota = await get_user_quota(db, user_id)
    if quota:
        quota.tokens_used = max(0, quota.tokens_used - amount)
        quota.lifetime_tokens_used = max(0, quota.lifetime_tokens_used - amount)
        await db.flush()
    db.info.setdefault("pending_quota_redis", []).append((user_id, -amount))


async def apply_pending_quota_redis(db: AsyncSession) -> None:
    """Apply the Redis quota deltas queued by this session's refunds. Call
    right after a successful commit."""
    for user_id, delta in db.info.pop("pending_quota_redis", []):
        await incr_quota_redis(user_id, delta)


async def _end_mesh_job(db: AsyncSession, job_id: int, status: MeshJobStatus, **values) -> bool:
    """Move an ACTIVE (queued or rendering) job to a terminal ``status`` and
    refund its reservation, exactly once: the UPDATE is conditional on the
    job still being active, and only the caller whose UPDATE matched refunds.
    Two racing callers (runner vs. API cancel, or two runners) cannot both
    refund. Returns whether this call ended the job. Caller commits."""
    row = (
        await db.execute(
            select(MeshJob.user_id, MeshJob.token_equivalent, MeshJob.request_id).where(MeshJob.id == job_id)
        )
    ).first()
    if row is None:
        return False
    result = await db.execute(
        update(MeshJob)
        .where(and_(MeshJob.id == job_id, MeshJob.status.in_(MESH_ACTIVE_STATUSES)))
        .values(status=status, completed_at=datetime.now(timezone.utc), **values)
    )
    ended = (result.rowcount or 0) == 1
    if ended and row.token_equivalent:
        await refund_mesh_tokens(db, row.user_id, row.token_equivalent)
    if ended:
        await _set_mesh_request_status(
            db, row.request_id,
            RequestStatus.CANCELLED if status == MeshJobStatus.CANCELLED else RequestStatus.FAILED,
            values.get("error_message"),
        )
    return ended


async def request_cancel_mesh_job(db: AsyncSession, job: MeshJob) -> None:
    """Flag a job for cancellation; the runner tells the worker. A job still
    QUEUED is cancelled outright and refunded (if the runner claimed it in the
    meantime, the flag alone stands and the runner cancels it). Caller commits."""
    await db.execute(update(MeshJob).where(MeshJob.id == job.id).values(cancel_requested=True))
    result = await db.execute(
        update(MeshJob)
        .where(and_(MeshJob.id == job.id, MeshJob.status == MeshJobStatus.QUEUED))
        .values(status=MeshJobStatus.CANCELLED, completed_at=datetime.now(timezone.utc))
    )
    if (result.rowcount or 0) == 1:
        if job.token_equivalent:
            await refund_mesh_tokens(db, job.user_id, job.token_equivalent)
        await _set_mesh_request_status(db, job.request_id, RequestStatus.CANCELLED)
    await db.flush()


async def claim_next_mesh_job(
    db: AsyncSession, worker_id: str, models: Optional[List[str]] = None,
    exclude_ids: Optional[List[int]] = None,
) -> Optional[MeshJob]:
    """Atomically claim the highest-priority QUEUED job (SELECT ... FOR UPDATE
    SKIP LOCKED) and mark it RENDERING. Commits. With ``models``, only jobs for
    those models are eligible, so a job whose model is down waits without
    blocking the others. A job flagged for cancellation IS claimed: the runner
    sees the flag first thing and cancels it with a refund (filtering it out
    here would strand a requeued, cancel-flagged job in the queue forever).
    ``exclude_ids``: jobs the runner still holds (a requeued job sits out its
    retry back-off in its old task; claiming it again would run it twice)."""
    if models is not None and not models:
        return None
    query = select(MeshJob.id).where(MeshJob.status == MeshJobStatus.QUEUED)
    if models is not None:
        query = query.where(MeshJob.model.in_(list(models)))
    if exclude_ids:
        query = query.where(MeshJob.id.notin_(list(exclude_ids)))
    candidate = (
        await db.execute(
            query.order_by(MeshJob.priority.desc(), MeshJob.id.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
    ).scalar_one_or_none()
    if candidate is None:
        return None
    await db.execute(
        update(MeshJob)
        .where(MeshJob.id == candidate)
        .values(
            status=MeshJobStatus.RENDERING,
            claimed_by=worker_id,
            started_at=func.coalesce(MeshJob.started_at, func.now()),
            heartbeat_at=func.now(),
            stage="queued",
        )
    )
    await db.commit()
    return (await db.execute(select(MeshJob).where(MeshJob.id == candidate))).scalar_one_or_none()


def mesh_job_snapshot(job: MeshJob) -> dict:
    """A detached dict of everything the runner needs (never a session-bound
    ORM object: a job is driven across many awaits)."""
    return {
        "id": job.id,
        "job_uuid": job.job_uuid,
        "user_id": job.user_id,
        "model": job.model,
        "seed": job.seed,
        "texture": bool(job.texture),
        "texture_size": job.texture_size,
        "target_faces": job.target_faces,
        "remove_background": job.remove_background,
        "model_options": dict(job.model_options or {}),
        "input_content_type": job.input_content_type,
        "attempts": job.attempts or 0,
        "token_equivalent": job.token_equivalent,
        "backend_id": job.backend_id,
        "backend_job_id": job.backend_job_id,
        "started_at": _ensure_aware(job.started_at),
    }


async def list_stale_rendering_mesh_jobs(db: AsyncSession, threshold_seconds: int) -> list[dict]:
    """Snapshots of RENDERING jobs whose heartbeat lapsed (their runner is
    gone); the reconcile loop asks the worker what happened to each."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=threshold_seconds)
    result = await db.execute(
        select(MeshJob)
        .where(
            and_(
                MeshJob.status == MeshJobStatus.RENDERING,
                or_(MeshJob.heartbeat_at.is_(None), MeshJob.heartbeat_at < cutoff),
            )
        )
        .order_by(MeshJob.id.asc())
    )
    return [mesh_job_snapshot(j) for j in result.scalars().all()]


async def readopt_mesh_job(
    db: AsyncSession, job_id: int, worker_id: str, threshold_seconds: int
) -> bool:
    """Claim a stale RENDERING job for ``worker_id`` only if it is still
    RENDERING and still stale, so two runners never reconcile the same job."""
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=threshold_seconds)
    result = await db.execute(
        update(MeshJob)
        .where(
            and_(
                MeshJob.id == job_id,
                MeshJob.status == MeshJobStatus.RENDERING,
                or_(MeshJob.heartbeat_at.is_(None), MeshJob.heartbeat_at < cutoff),
            )
        )
        .values(claimed_by=worker_id, heartbeat_at=datetime.now(timezone.utc))
    )
    await db.commit()
    return (result.rowcount or 0) > 0


async def update_mesh_job(db: AsyncSession, job_id: int, **fields) -> None:
    """Set fields on a job (progress, stage, backend ids, attempts...) and bump
    its heartbeat. Commits."""
    fields.setdefault("heartbeat_at", datetime.now(timezone.utc))
    await db.execute(update(MeshJob).where(MeshJob.id == job_id).values(**fields))
    await db.commit()


async def requeue_mesh_job(db: AsyncSession, job_id: int, *, attempts: Optional[int] = None,
                           clear_backend: bool = False) -> None:
    """Put a RENDERING job back in the queue (worker lost it, or no backend).
    A job already terminal is left alone, and a job flagged for cancellation
    is cancelled (and refunded) instead of requeued. Commits."""
    job = await get_mesh_job_by_id(db, job_id)
    if job is None or job.status != MeshJobStatus.RENDERING:
        return
    if job.cancel_requested:
        await _end_mesh_job(db, job_id, MeshJobStatus.CANCELLED)
        await db.commit()
        await apply_pending_quota_redis(db)
        return
    # started_at is cleared so the next attempt gets the full wall-clock limit
    # (the retry cap, not the clock, bounds how often a job re-runs).
    values: dict = {"status": MeshJobStatus.QUEUED, "claimed_by": None, "stage": None, "started_at": None}
    if attempts is not None:
        values["attempts"] = attempts
    if clear_backend:
        values.update(backend_id=None, backend_job_id=None)
    await db.execute(
        update(MeshJob)
        .where(and_(MeshJob.id == job_id, MeshJob.status == MeshJobStatus.RENDERING))
        .values(**values)
    )
    await db.commit()


async def complete_mesh_job(
    db: AsyncSession,
    job_id: int,
    *,
    output_size_bytes: int,
    output_sha256: Optional[str],
    preview_size_bytes: int,
    faces: Optional[int],
    vertices: Optional[int],
    gpu_seconds: int,
) -> bool:
    """Mark a RENDERING job COMPLETED with its outputs (the reservation stays
    charged). Returns False when the job had already ended (cancelled or
    failed meanwhile) or no longer exists: it is never resurrected. Commits."""
    result = await db.execute(
        update(MeshJob)
        .where(and_(MeshJob.id == job_id, MeshJob.status == MeshJobStatus.RENDERING))
        .values(
            status=MeshJobStatus.COMPLETED,
            progress=100.0,
            stage="done",
            completed_at=datetime.now(timezone.utc),
            output_size_bytes=output_size_bytes,
            output_sha256=output_sha256,
            preview_size_bytes=preview_size_bytes,
            faces=faces,
            vertices=vertices,
            gpu_seconds=gpu_seconds,
        )
    )
    done = (result.rowcount or 0) == 1
    if done:
        request_id = (await db.execute(select(MeshJob.request_id).where(MeshJob.id == job_id))).scalar_one_or_none()
        await _set_mesh_request_status(db, request_id, RequestStatus.COMPLETED)
    await db.commit()
    return done


async def expire_stale_queued_mesh_jobs(db: AsyncSession, max_age_seconds: int) -> int:
    """Fail (and refund) QUEUED jobs older than ``max_age_seconds``: their
    model's worker never came back, and they would otherwise hold their token
    reservation and the user's in-flight slots forever. Returns how many."""
    if max_age_seconds <= 0:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)
    ids = (
        await db.execute(
            select(MeshJob.id).where(and_(MeshJob.status == MeshJobStatus.QUEUED, MeshJob.created_at < cutoff))
        )
    ).scalars().all()
    ended = 0
    for job_id in ids:
        if await _end_mesh_job(
            db, job_id, MeshJobStatus.FAILED, error_code="queue_timeout",
            error_message=f"no 3D server picked up the job within {max_age_seconds // 3600} hours",
        ):
            ended += 1
    await db.commit()
    await apply_pending_quota_redis(db)
    return ended


async def fail_mesh_job(db: AsyncSession, job_id: int, *, error_code: str, error_message: str) -> None:
    """Mark an active job FAILED and refund its reservation, exactly once. Commits."""
    await _end_mesh_job(
        db, job_id, MeshJobStatus.FAILED,
        error_code=(error_code or "failed")[:64],
        error_message=error_message[:1000] if error_message else error_message,
    )
    await db.commit()
    await apply_pending_quota_redis(db)


async def mark_mesh_job_cancelled(db: AsyncSession, job_id: int) -> None:
    """Mark an active job CANCELLED and refund its reservation, exactly once. Commits."""
    await _end_mesh_job(db, job_id, MeshJobStatus.CANCELLED)
    await db.commit()
    await apply_pending_quota_redis(db)


async def is_mesh_job_cancel_requested(db: AsyncSession, job_id: int) -> bool:
    """True when the job is flagged for cancellation, or its row is gone (the
    user or the job was deleted mid-run): either way the runner must stop."""
    result = await db.execute(select(MeshJob.cancel_requested).where(MeshJob.id == job_id))
    row = result.first()
    return True if row is None else bool(row[0])


async def get_mesh_queue_position(db: AsyncSession, job: MeshJob) -> tuple[int, int]:
    """(position, depth) of a QUEUED job in the shared queue (1 = next).
    Position 0 means the job is not waiting."""
    depth = int(
        (await db.execute(
            select(func.count(MeshJob.id)).where(MeshJob.status == MeshJobStatus.QUEUED)
        )).scalar() or 0
    )
    if job.status != MeshJobStatus.QUEUED:
        return 0, depth
    ahead = int(
        (await db.execute(
            select(func.count(MeshJob.id)).where(
                and_(
                    MeshJob.status == MeshJobStatus.QUEUED,
                    or_(
                        MeshJob.priority > job.priority,
                        and_(MeshJob.priority == job.priority, MeshJob.id < job.id),
                    ),
                )
            )
        )).scalar() or 0
    )
    return ahead + 1, depth


async def delete_mesh_job(db: AsyncSession, job: MeshJob) -> None:
    """Delete a terminal job's row and its files. Commits.

    Files are rebuilt from (root, user_id, job_uuid), never from a stored path,
    and removed after the commit (a crash in between leaves orphan files, which
    retention ignores but are harmless)."""
    from backend.app.services.mesh_store import remove_job_files
    from backend.app.settings import get_settings

    user_id, job_uuid, ctype = job.user_id, job.job_uuid, job.input_content_type
    await db.execute(delete(MeshJob).where(MeshJob.id == job.id))
    await db.commit()
    remove_job_files(get_settings().mesh_storage_path, user_id, job_uuid, ctype)


async def list_expired_mesh_jobs(db: AsyncSession, cutoff: datetime, limit: int) -> list[MeshJob]:
    """Terminal jobs finished (or created, if never finished) before cutoff."""
    result = await db.execute(
        select(MeshJob)
        .where(
            and_(
                MeshJob.status.in_(MESH_TERMINAL_STATUSES),
                func.coalesce(MeshJob.completed_at, MeshJob.created_at) < cutoff,
            )
        )
        .order_by(MeshJob.id.asc())
        .limit(limit)
    )
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Device Linking CRUD
# ---------------------------------------------------------------------------


async def create_device_link_request(
    db: AsyncSession,
    device_name: str,
    platform: str,
    approval_token: str,
    expires_at: datetime,
    client_version: Optional[str] = None,
    ip_address: Optional[str] = None,
    user_agent: Optional[str] = None,
) -> DeviceLinkRequest:
    """Create a new device link request."""
    req = DeviceLinkRequest(
        device_name=device_name,
        platform=platform,
        client_version=client_version,
        ip_address=ip_address,
        user_agent=user_agent,
        approval_token=approval_token,
        expires_at=expires_at,
        status=DeviceLinkRequestStatus.PENDING,
    )
    db.add(req)
    await db.flush()
    return req


async def get_device_link_request_by_token(
    db: AsyncSession,
    approval_token: str,
    for_update: bool = False,
) -> Optional[DeviceLinkRequest]:
    """Get a device link request by its approval token. ``for_update`` locks
    the row, so two reviews or two claims cannot both succeed."""
    query = (
        select(DeviceLinkRequest)
        .where(DeviceLinkRequest.approval_token == approval_token)
        .execution_options(populate_existing=True)
    )
    if for_update:
        query = query.with_for_update()
    result = await db.execute(query)
    return result.scalar_one_or_none()


async def approve_device_link_request(
    db: AsyncSession,
    request_id: int,
    user_id: int,
    claim_expires_at: datetime,
) -> Optional[DeviceLinkRequest]:
    """Approve a device link request. The client has until
    ``claim_expires_at`` to collect its key."""
    result = await db.execute(
        select(DeviceLinkRequest).where(DeviceLinkRequest.id == request_id)
    )
    req = result.scalar_one_or_none()
    if req:
        req.status = DeviceLinkRequestStatus.APPROVED
        req.user_id = user_id
        req.reviewed_at = datetime.now(timezone.utc)
        req.expires_at = claim_expires_at
        await db.flush()
    return req


async def deny_device_link_request(
    db: AsyncSession,
    request_id: int,
    user_id: int,
) -> Optional[DeviceLinkRequest]:
    """Deny a device link request."""
    result = await db.execute(
        select(DeviceLinkRequest).where(DeviceLinkRequest.id == request_id)
    )
    req = result.scalar_one_or_none()
    if req:
        req.status = DeviceLinkRequestStatus.DENIED
        req.user_id = user_id
        req.reviewed_at = datetime.now(timezone.utc)
        await db.flush()
    return req


async def expire_device_link_request(
    db: AsyncSession,
    request_id: int,
) -> Optional[DeviceLinkRequest]:
    """Mark a device link request as expired."""
    result = await db.execute(
        select(DeviceLinkRequest).where(DeviceLinkRequest.id == request_id)
    )
    req = result.scalar_one_or_none()
    if req and req.status == DeviceLinkRequestStatus.PENDING:
        req.status = DeviceLinkRequestStatus.EXPIRED
        await db.flush()
    return req


async def get_user_device_link_requests(
    db: AsyncSession,
    user_id: int,
    status: Optional[DeviceLinkRequestStatus] = None,
) -> List[DeviceLinkRequest]:
    """Get device link requests for a user."""
    query = select(DeviceLinkRequest).where(DeviceLinkRequest.user_id == user_id)
    if status:
        query = query.where(DeviceLinkRequest.status == status)
    query = query.order_by(DeviceLinkRequest.created_at.desc())
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_pending_device_link_requests(
    db: AsyncSession,
    user_id: Optional[int] = None,
) -> List[DeviceLinkRequest]:
    """Get pending device link requests (optionally for a specific user)."""
    query = select(DeviceLinkRequest).where(
        DeviceLinkRequest.status == DeviceLinkRequestStatus.PENDING
    )
    if user_id:
        query = query.where(DeviceLinkRequest.user_id == user_id)
    query = query.order_by(DeviceLinkRequest.created_at.asc())
    result = await db.execute(query)
    return list(result.scalars().all())


# ---------------------------------------------------------------------------
# Allowed Device Apps CRUD
# ---------------------------------------------------------------------------


async def create_allowed_device_app(
    db: AsyncSession,
    app_slug: str,
    app_name: str,
    created_by: Optional[int] = None,
    description: Optional[str] = None,
) -> AllowedDeviceApp:
    """Create a new allowed device app."""
    app = AllowedDeviceApp(
        app_slug=app_slug,
        app_name=app_name,
        description=description,
        created_by=created_by,
        is_active=True,
    )
    db.add(app)
    await db.flush()
    return app


async def get_allowed_device_app_by_slug(
    db: AsyncSession,
    app_slug: str,
) -> Optional[AllowedDeviceApp]:
    """Get an allowed device app by its slug."""
    result = await db.execute(
        select(AllowedDeviceApp).where(AllowedDeviceApp.app_slug == app_slug)
    )
    return result.scalar_one_or_none()


async def device_app_allowed(db: AsyncSession, app_slug: Optional[str]) -> bool:
    """Whether a client may request a device link. An empty allowlist is open
    to any client; otherwise the request must name an active app. The slug is
    self-reported, so this is a policy gate and not authentication."""
    if app_slug:
        app = await get_allowed_device_app_by_slug(db, app_slug)
        return bool(app and app.is_active)
    result = await db.execute(select(AllowedDeviceApp.id).limit(1))
    return result.first() is None


async def get_allowed_device_apps(
    db: AsyncSession,
    active_only: bool = False,
) -> List[AllowedDeviceApp]:
    """Get all allowed device apps."""
    query = select(AllowedDeviceApp)
    if active_only:
        query = query.where(AllowedDeviceApp.is_active == True)
    query = query.order_by(AllowedDeviceApp.app_name.asc())
    result = await db.execute(query)
    return list(result.scalars().all())


async def update_allowed_device_app(
    db: AsyncSession,
    app_id: int,
    is_active: Optional[bool] = None,
    app_name: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[AllowedDeviceApp]:
    """Update an allowed device app."""
    result = await db.execute(
        select(AllowedDeviceApp).where(AllowedDeviceApp.id == app_id)
    )
    app = result.scalar_one_or_none()
    if app:
        if is_active is not None:
            app.is_active = is_active
        if app_name is not None:
            app.app_name = app_name
        if description is not None:
            app.description = description
        await db.flush()
    return app


async def delete_allowed_device_app(
    db: AsyncSession,
    app_id: int,
) -> bool:
    """Delete an allowed device app."""
    result = await db.execute(
        select(AllowedDeviceApp).where(AllowedDeviceApp.id == app_id)
    )
    app = result.scalar_one_or_none()
    if app:
        await db.delete(app)
        await db.flush()
        return True
    return False
