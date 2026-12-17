############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# models.py: SQLAlchemy ORM models for all database entities
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""SQLAlchemy database models for MindRouter."""

import decimal
from datetime import datetime
from enum import Enum as PyEnum
from typing import List, Optional
import uuid

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.mysql import MEDIUMTEXT
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base, TimestampMixin, SoftDeleteMixin

# Use enum values (lowercase) for database storage, not enum names (uppercase)
_enum_values = lambda obj: [e.value for e in obj]


# Enums
class UserRole(str, PyEnum):
    """User role types."""
    STUDENT = "student"
    STAFF = "staff"
    FACULTY = "faculty"
    ADMIN = "admin"


class ApiKeyStatus(str, PyEnum):
    """API key status types."""
    ACTIVE = "active"
    REVOKED = "revoked"
    EXPIRED = "expired"


class BackendEngine(str, PyEnum):
    """Backend engine types."""
    OLLAMA = "ollama"
    VLLM = "vllm"
    DIFFUSION = "diffusion"
    VIDEO = "video"
    # Voice services (migration 072). Both speak an OpenAI-compatible
    # /health + /v1/models, so they reuse VLLMAdapter for health and
    # discovery exactly as `diffusion` does.
    TTS = "tts"
    STT = "stt"
    # DLP / GLiNER scan service (migration 077). A fleet member for status +
    # GPU/power telemetry (via the per-node sidecar) that serves NO models:
    # its adapter discovers zero models, so it is never eligible for inference
    # routing and never appears in the model catalog. Health path is /healthz.
    DLP = "dlp"
    # System One decision server (migration 087): Clef behind clef_service,
    # Laya. Like DLP it is a fleet member for status + GPU telemetry and
    # discovers NO models, so it never takes chat traffic. /v1/systemone
    # reaches it through decisions.upstreams (matched by URL). Health: /health.
    DECISION = "decision"
    # Matting (background-removal) server (migration 089): matting_service,
    # which makes the alpha matte for `background: "transparent"` on the
    # images API. Like DLP and DECISION it discovers NO models. The images
    # path reaches it through img.matting_url (matched by URL). Health: /health.
    MATTING = "matting"
    # Image-to-3D mesh worker (migration 091): mesh-worker/, driven
    # asynchronously by mesh_runner through /v1/meshes. Like `video` it speaks
    # OpenAI-compatible /health + /v1/models, so it reuses VLLMAdapter for
    # health and discovery; its models get modality `mesh_generation`.
    MESH = "mesh"
    # System One: Extract server (migration 092): Cloudflare Clairic behind
    # clairic_service. Like DECISION it discovers NO models; /v1/systemone/extract
    # reaches it through extract.upstreams (matched by URL). Health: /health.
    EXTRACT = "extract"


# Engines that serve no chat models: fleet members for status and telemetry
# only, never routable and never in the model catalog.
MODELLESS_ENGINES = (BackendEngine.DLP, BackendEngine.DECISION, BackendEngine.MATTING, BackendEngine.EXTRACT)


class BackendStatus(str, PyEnum):
    """Backend health status."""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    DISABLED = "disabled"
    DRAINING = "draining"
    UNKNOWN = "unknown"


class NodeStatus(str, PyEnum):
    """Node health status."""
    ONLINE = "online"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class RequestStatus(str, PyEnum):
    """Request processing status."""
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class QuotaRequestStatus(str, PyEnum):
    """Quota request status."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class ServiceKeyRequestStatus(str, PyEnum):
    """Service key request status."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class PaidKeyRequestStatus(str, PyEnum):
    """Paid-key request status (billing account verification)."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"


class Modality(str, PyEnum):
    """Request modality types."""
    CHAT = "chat"
    COMPLETION = "completion"
    EMBEDDING = "embedding"
    MULTIMODAL = "multimodal"
    RERANKING = "reranking"
    TTS = "tts"
    STT = "stt"
    IMAGE_GENERATION = "image_generation"
    VIDEO_GENERATION = "video_generation"
    MESH_GENERATION = "mesh_generation"


# --- Image-to-mesh enums (see docs/mesh-api.md) ----------------------------
class MeshJobStatus(str, PyEnum):
    """Lifecycle of an image-to-mesh job (gateway-side view)."""
    QUEUED = "queued"
    RENDERING = "rendering"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# --- Video generation enums (see docs/video-generation-plan.md) -----------
class VideoJobStatus(str, PyEnum):
    """Lifecycle of a video job (gateway-side, orchestration view)."""
    QUEUED = "queued"
    PLANNING = "planning"
    RENDERING = "rendering"
    ASSEMBLING = "assembling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoShotStatus(str, PyEnum):
    """Per-shot render lifecycle."""
    PENDING = "pending"
    QUEUED = "queued"
    RENDERING = "rendering"
    RENDERED = "rendered"
    FAILED = "failed"
    SKIPPED = "skipped"


class VideoQuality(str, PyEnum):
    DRAFT = "draft"
    STANDARD = "standard"
    FINAL = "final"


class VideoSeedPolicy(str, PyEnum):
    FIXED = "fixed"
    PER_SHOT = "per_shot"


class VideoTransition(str, PyEnum):
    CUT = "cut"
    CROSSFADE = "crossfade"
    CONTINUE = "continue"


class VideoShotType(str, PyEnum):
    """A shot is either model-GENERATED or a user-supplied SOURCE clip.

    ``source`` is Phase 2 (user-supplied clips, decision #4); the column
    exists in v1 so later phases are additive. v1 only creates ``generated``.
    """
    GENERATED = "generated"
    SOURCE = "source"


class VideoAssetKind(str, PyEnum):
    REFERENCE = "reference"
    KEYFRAME = "keyframe"
    UPLOAD = "upload"
    SOURCE_CLIP = "source_clip"   # user-supplied clip (Phase 2, decision #4)
    SHOT_OUTPUT = "shot_output"
    FINAL = "final"


# Group Model
class Group(Base, TimestampMixin):
    """User group for authorization and quota defaults."""

    __tablename__ = "groups"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    token_budget: Mapped[int] = mapped_column(BigInteger, nullable=False, default=100000)
    rpm_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=30)
    scheduler_weight: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_admin: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_auditor: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    api_key_expiry_days: Mapped[int] = mapped_column(Integer, nullable=False, default=45)
    max_api_keys: Mapped[int] = mapped_column(Integer, nullable=False, default=16)

    @property
    def has_admin_read(self) -> bool:
        """True if this group grants read-only admin access (admin or auditor)."""
        return self.is_admin or self.is_auditor

    # Relationships
    users: Mapped[List["User"]] = relationship("User", back_populates="group")


# User and Authentication Models
class User(Base, TimestampMixin, SoftDeleteMixin):
    """User account model."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    uuid: Mapped[str] = mapped_column(
        String(36), unique=True, nullable=False, default=lambda: str(uuid.uuid4())
    )
    username: Mapped[str] = mapped_column(String(100), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    password_hash: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    azure_oid: Mapped[Optional[str]] = mapped_column(String(36), unique=True, nullable=True, index=True)
    # Generic SSO identity for non-Azure providers ("google" | "oidc" | "saml").
    sso_provider: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    sso_subject: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, values_callable=_enum_values), nullable=False, default=UserRole.STUDENT
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    last_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # When the person last signed in to MindRouter ITSELF (password or any
    # SSO). Never set by a registered app creating or refreshing the account,
    # which does bump last_login_at. NULL = the account exists only through an
    # app (e.g. VandalChat). Used to choose bulk-email audiences (migration 088).
    last_direct_login_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    # False when the group was assigned without the directory attribute that
    # normally decides it — an app can provision from an id_token, which does
    # not carry jobTitle. Settled on the user's first direct MindRouter
    # sign-in, where Graph data is available (migration 074).
    group_classified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("1")
    )

    # Group membership
    # NOT NULL in the database since migration 009 — the model must match,
    # or code that assigns None looks safe and fails at INSERT time.
    group_id: Mapped[int] = mapped_column(Integer, ForeignKey("groups.id"), nullable=False)

    # Profile fields
    college: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    department: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    intended_use: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Feature access
    #
    # image_generation_enabled is TRI-STATE (migration 075): NULL inherits the
    # `img.enabled_by_default` global, True forces ON, False forces OFF. Never
    # read it directly — a nullable boolean is falsy, so `if not user.x` denies
    # every inheriting user. Resolve through services/feature_access.py.
    #
    # NEITHER `default=` NOR `server_default=` may come back. Both defeat
    # inheritance for new accounts, and the second is the subtle one: with a
    # server default present SQLAlchemy omits the column from the INSERT even
    # when it is explicitly assigned None, so every SSO- and app-provisioned
    # user would be written force-OFF.
    image_generation_enabled: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    # Video remains a plain opt-in boolean — deliberately not changed here.
    video_generation_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default="0")
    # Image-to-mesh (3D) access: a plain opt-in boolean, like video.
    mesh_generation_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default="0")

    # Agreement tracking
    agreement_version_accepted: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    agreement_accepted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    group: Mapped[Optional["Group"]] = relationship("Group", back_populates="users")
    api_keys: Mapped[List["ApiKey"]] = relationship("ApiKey", back_populates="user", foreign_keys="ApiKey.user_id")
    quota: Mapped[Optional["Quota"]] = relationship("Quota", back_populates="user", uselist=False)
    quota_requests: Mapped[List["QuotaRequest"]] = relationship(
        "QuotaRequest", back_populates="user", foreign_keys="QuotaRequest.user_id"
    )
    requests: Mapped[List["Request"]] = relationship("Request", back_populates="user")

    @property
    def account_type(self) -> str:
        """Account classification for the admin UI: "admin" > "sso" > "local".

        Requires .group to be eager-loaded when accessed from async contexts.
        """
        if self.group is not None and self.group.is_admin:
            return "admin"
        if self.azure_oid or self.sso_subject:
            return "sso"
        return "local"

    __table_args__ = (
        Index("ix_users_role_active", "role", "is_active"),
        Index("ix_users_group_active", "group_id", "is_active"),
        Index("uq_users_sso_identity", "sso_provider", "sso_subject", unique=True),
    )


class ApiKey(Base, TimestampMixin):
    """API key model."""

    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    # SHA-256 hexdigest of the full key for O(1) hot-path lookup; nullable —
    # pre-069 keys are backfilled on first successful Argon2 verification
    key_sha256: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True, index=True)
    key_prefix: Mapped[str] = mapped_column(String(12), nullable=False)  # First 8 chars for identification
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    status: Mapped[ApiKeyStatus] = mapped_column(
        Enum(ApiKeyStatus, values_callable=_enum_values), nullable=False, default=ApiKeyStatus.ACTIVE
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    usage_count: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)

    # Rate limiting overrides (null = use quota defaults)
    rpm_limit: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Service key fields
    is_service: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    service_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    service_contacts: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON
    data_risk_level: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    compliance_tags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON
    promoted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    promoted_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    revocation_requested_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    revocation_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Forwarded-user attribution switch for a service key (F-4ce508346b
    # follow-up): when True, the X-OpenWebUI-User-Email header is read and the
    # request is attributed to that user (existing account, or a ghost minted
    # for an unseen email); when False (the default), the header is ignored and
    # the request lands on the key's owner. The admin sets this at approval
    # time in the service-endpoint panel.
    allow_ghost_creation: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("0")
    )
    # RETIRED: the per-key assertion secret for the signed identity header. The
    # signed-identity path was removed (the ghost toggle is now the whole
    # attribution control); the column remains for keys promoted while it
    # existed and is never read or written. Kept out of exports as
    # credential-shaped material (crud._SECRET_TABLE_COLUMNS).
    assertion_secret_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # Expiry-reminder watermarks: set when the early/urgent email is sent,
    # cleared on renewal so a renewed key is reminded again next cycle.
    reminder_early_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    reminder_urgent_sent_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Archived token offsets — retention rolls up per-key totals here
    # before deleting old requests, so lifetime counters stay accurate.
    archived_total_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_request_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")

    # --- Registered-app integration (migration 073) -----------------------
    # Which registered app minted this key. NULL for hand-created keys.
    # ATTRIBUTION ONLY — policy comes from the owning user's group, because a
    # person who uses both an app and the API directly is one user with one
    # token budget and one share of the scheduler.
    app_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("apps.id"), nullable=True)
    # Comma-separated scope allowlist. NULL means legacy: privilege is derived
    # from the owner's group exactly as it always was. A non-NULL value can
    # only REMOVE privilege, never add it — see security/scopes.py.
    scopes: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # Hidden from the owning user's own dashboard: they never chose this key
    # and cannot meaningfully rotate it — the app does that for them.
    hidden: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("0"))

    # --- Paid-key entitlement (migration 096) ------------------------------
    # Set when an admin approves this key's paid-key request (billing account
    # code verified). The inference gate reads is_paid from the key alone, with
    # no join to the request table. billing_account_code is recorded for the
    # audit trail and the monthly billing report.
    is_paid: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("0"))
    billing_account_code: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="api_keys", foreign_keys=[user_id])
    promoted_by_user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[promoted_by])
    requests: Mapped[List["Request"]] = relationship("Request", back_populates="api_key")
    app: Mapped[Optional["App"]] = relationship("App", foreign_keys=[app_id])

    __table_args__ = (
        Index("ix_api_keys_status_user", "status", "user_id"),
        Index("ix_api_keys_is_service", "is_service"),
        Index("ix_api_keys_app_id", "app_id"),
        Index("ix_api_keys_is_paid", "is_paid"),
    )


class App(Base, TimestampMixin):
    """A registered first-party application allowed to provision its own users.

    Exists so an app can be granted a bounded credential instead of full
    deployment admin, which was previously the only way to let something
    create users and mint keys.
    """

    __tablename__ = "apps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active", server_default="active")

    # The Entra application (client) ID whose id_tokens this app may present.
    # An incoming token's `aud` must equal this EXACTLY — accepting any token
    # from the tenant would let every app in the tenant provision accounts.
    entra_client_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    entra_tenant_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # Lifetime of the per-user keys this app mints. They are rotated silently
    # on each user login, so this bounds how long a leaked key stays useful.
    key_ttl_days: Mapped[int] = mapped_column(Integer, nullable=False, default=30, server_default="30")

    # Detach-not-delete (migration 070): deleting an admin must not destroy
    # the apps they registered.
    created_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    creator: Mapped[Optional["User"]] = relationship("User", foreign_keys=[created_by])


class Quota(Base, TimestampMixin):
    """User quota and limits."""

    __tablename__ = "quotas"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id"), unique=True, nullable=False
    )

    # Token usage (budget comes from user's group)
    tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    lifetime_tokens_used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    budget_period_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    budget_period_days: Mapped[int] = mapped_column(Integer, nullable=False, default=30)

    # Rate limits
    rpm_limit: Mapped[int] = mapped_column(Integer, nullable=False, default=30)

    # Scheduler weight override (null = use role default)
    # Per-user budget override. NULL inherits the group budget (the norm);
    # 0 means unlimited, exactly as it does on the group. Set when an admin
    # approves a quota-increase request — see core/quota_budget.py, which
    # is the only place this may be resolved.
    token_budget_override: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    weight_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Archived offsets — accumulated totals from requests deleted by retention.
    # Metric queries add these to live SUM(requests.*) so totals stay correct.
    archived_total_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_request_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="quota")


class QuotaRequest(Base, TimestampMixin):
    """Request for quota increase or API key."""

    __tablename__ = "quota_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    # For new user API key requests
    requester_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    requester_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    affiliation: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    request_type: Mapped[str] = mapped_column(String(50), nullable=False)  # "api_key" or "quota_increase"
    justification: Mapped[str] = mapped_column(Text, nullable=False)
    requested_tokens: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    requested_rpm: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    status: Mapped[QuotaRequestStatus] = mapped_column(
        Enum(QuotaRequestStatus, values_callable=_enum_values), nullable=False, default=QuotaRequestStatus.PENDING
    )

    # Admin review
    reviewed_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    review_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    user: Mapped[Optional["User"]] = relationship(
        "User", back_populates="quota_requests", foreign_keys=[user_id]
    )
    reviewer: Mapped[Optional["User"]] = relationship("User", foreign_keys=[reviewed_by])

    __table_args__ = (
        Index("ix_quota_requests_status", "status"),
    )


class ServiceKeyRequest(Base, TimestampMixin):
    """Request to promote an API key to a service key."""

    __tablename__ = "service_key_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_key_id: Mapped[int] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=False)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    service_name: Mapped[str] = mapped_column(String(200), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    alternative_contacts: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON
    data_risk_level: Mapped[str] = mapped_column(String(20), nullable=False, default="low")
    compliance_tags: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON
    compliance_other: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[ServiceKeyRequestStatus] = mapped_column(
        Enum(ServiceKeyRequestStatus, values_callable=_enum_values),
        nullable=False,
        default=ServiceKeyRequestStatus.PENDING,
    )

    # Admin review
    reviewed_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    review_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    api_key: Mapped["ApiKey"] = relationship("ApiKey")
    user: Mapped["User"] = relationship("User", foreign_keys=[user_id])
    reviewer: Mapped[Optional["User"]] = relationship("User", foreign_keys=[reviewed_by])

    __table_args__ = (
        Index("ix_service_key_requests_status", "status"),
    )


class PaidKeyRequest(Base, TimestampMixin):
    """Request to make an API key a paid key (billing account verification).

    Mirrors ServiceKeyRequest: the user designates one of their existing keys
    and supplies an institutional billing account code; an admin verifies the
    code exists and approves or denies. On approval the designated key gets
    ``is_paid=True`` and the code recorded, in the same transaction.
    """

    __tablename__ = "paid_key_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_key_id: Mapped[int] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=False)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    billing_account_code: Mapped[str] = mapped_column(String(100), nullable=False)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[PaidKeyRequestStatus] = mapped_column(
        Enum(PaidKeyRequestStatus, values_callable=_enum_values),
        nullable=False,
        default=PaidKeyRequestStatus.PENDING,
    )

    # Admin review
    reviewed_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    review_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    api_key: Mapped["ApiKey"] = relationship("ApiKey", foreign_keys=[api_key_id])
    user: Mapped["User"] = relationship("User", foreign_keys=[user_id])
    reviewer: Mapped[Optional["User"]] = relationship("User", foreign_keys=[reviewed_by])

    __table_args__ = (
        Index("ix_paid_key_requests_status", "status"),
    )


class PaidUsage(Base):
    """Durable ledger of paid-model usage, for billing.

    One row per paid-model completion, written in the same transaction as the
    request's completion accounting. This table is the source of truth for the
    monthly billing report and is deliberately NOT touched by retention: the
    requests table's archived_* offsets are per-user / per-key / per-model
    only, with no user x model cross, so they cannot reconstruct a per-user
    per-model bill once the request rows are deleted. The price in force at
    completion is snapshotted here (price_per_million_*) along with the
    computed cost, so a later price change never distorts a bill already
    incurred. request_uuid is unique, making the write idempotent against the
    completion path's retries.
    """

    __tablename__ = "paid_usage"

    # SQLite (unit tests) only autoincrements an INTEGER primary key.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    )
    # NULL once the account is deleted: the charge outlives the user, and
    # billed_to keeps who it belongs to (migration 102).
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    api_key_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=True)
    billed_to: Mapped[Optional[str]] = mapped_column(String(600), nullable=True)
    model: Mapped[str] = mapped_column(String(200), nullable=False)

    prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # Price snapshot (USD per 1M tokens) + the computed cost, both fixed at
    # write time.
    price_per_million_prompt: Mapped[decimal.Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    price_per_million_completion: Mapped[decimal.Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    cost_usd: Mapped[decimal.Decimal] = mapped_column(Numeric(12, 6), nullable=False)

    # Idempotency: the completion path retries; a retried write must not bill
    # twice. One ledger row per request.
    request_uuid: Mapped[str] = mapped_column(String(36), unique=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[user_id])
    api_key: Mapped[Optional["ApiKey"]] = relationship("ApiKey", foreign_keys=[api_key_id])

    __table_args__ = (
        Index("ix_paid_usage_user_created", "user_id", "created_at"),
        Index("ix_paid_usage_created", "created_at"),
    )


# Node Models
class Node(Base, TimestampMixin):
    """Physical server node with GPU hardware and sidecar agent."""

    __tablename__ = "nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    hostname: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    sidecar_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    status: Mapped[NodeStatus] = mapped_column(
        Enum(NodeStatus, values_callable=_enum_values), nullable=False, default=NodeStatus.UNKNOWN
    )

    # Sidecar authentication
    sidecar_key: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Hardware info (populated by sidecar)
    gpu_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    driver_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    cuda_version: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    sidecar_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Server power (IPMI DCMI, populated by sidecar)
    server_power_watts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    gpu_devices: Mapped[List["GPUDevice"]] = relationship("GPUDevice", back_populates="node")
    backends: Mapped[List["Backend"]] = relationship("Backend", back_populates="node")
    node_telemetry: Mapped[List["NodeTelemetry"]] = relationship(
        "NodeTelemetry", back_populates="node", cascade="all, delete-orphan"
    )


class NodeTelemetry(Base):
    """Time-series telemetry snapshots for nodes (server-level power)."""

    __tablename__ = "node_telemetry"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    node_id: Mapped[int] = mapped_column(Integer, ForeignKey("nodes.id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Server-level power from IPMI DCMI
    server_power_watts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    # Sum of all GPU power draws on this node at this timestamp
    gpu_power_watts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Relationships
    node: Mapped["Node"] = relationship("Node", back_populates="node_telemetry")

    __table_args__ = (
        Index("ix_node_telemetry_node_time", "node_id", "timestamp"),
        # Covering index for cluster-wide power history queries that
        # filter by timestamp only (no node_id) — see migration 049.
        Index(
            "ix_node_telemetry_time_covering",
            "timestamp",
            "node_id",
            "server_power_watts",
            "gpu_power_watts",
        ),
    )


# Backend Models
class Backend(Base, TimestampMixin):
    """Backend inference server registration."""

    __tablename__ = "backends"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    url: Mapped[str] = mapped_column(String(500), unique=True, nullable=False)
    engine: Mapped[BackendEngine] = mapped_column(Enum(BackendEngine, values_callable=_enum_values), nullable=False)
    status: Mapped[BackendStatus] = mapped_column(
        Enum(BackendStatus, values_callable=_enum_values), nullable=False, default=BackendStatus.UNKNOWN
    )

    # Capabilities
    max_concurrent: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    gpu_memory_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    # Runtime state
    current_concurrent: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    consecutive_failures: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_health_check: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    last_success: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Priority/throughput hints
    priority: Mapped[int] = mapped_column(Integer, default=0, nullable=False)  # Higher = preferred
    throughput_score: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)

    # Latency EMA (persisted for restart resilience)
    latency_ema_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True, default=None)
    ttft_ema_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True, default=None)

    # Circuit breaker state
    live_failure_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    circuit_open_until: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Node association
    node_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("nodes.id"), nullable=True)
    gpu_indices: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)  # e.g. [0, 1] or null for all

    # Outbound credential (migration 099). PLAINTEXT shared secret sent as
    # ``Authorization: Bearer`` on every inference-proxy call to this backend
    # (health/discovery included). Empty = no header (internal, unauthenticated
    # backends). Set for external OpenAI-compatible providers. Redacted from
    # config exports (crud._SECRET_TABLE_COLUMNS); never rendered back into a
    # page (admin API returns ``api_key_set`` only).
    api_key: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Relationships
    node: Mapped[Optional["Node"]] = relationship("Node", back_populates="backends")
    models: Mapped[List["Model"]] = relationship("Model", back_populates="backend", cascade="all, delete-orphan")
    telemetry: Mapped[List["BackendTelemetry"]] = relationship("BackendTelemetry", back_populates="backend", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_backends_status_engine", "status", "engine"),
    )


class BackendTelemetry(Base):
    """Time-series telemetry snapshots for backends."""

    __tablename__ = "backend_telemetry"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    backend_id: Mapped[int] = mapped_column(Integer, ForeignKey("backends.id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # GPU metrics
    gpu_utilization: Mapped[Optional[float]] = mapped_column(Float, nullable=True)  # 0-100
    gpu_memory_used_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_memory_total_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_temperature: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_power_draw_watts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_fan_speed_percent: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Request metrics
    active_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    queued_requests: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    requests_per_second: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Model info
    loaded_models: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # List of model names

    # Relationships
    backend: Mapped["Backend"] = relationship("Backend", back_populates="telemetry")

    __table_args__ = (
        Index("ix_backend_telemetry_backend_time", "backend_id", "timestamp"),
        # Standalone timestamp index for retention DELETE ... WHERE timestamp < cutoff
        Index("ix_backend_telemetry_timestamp", "timestamp"),
    )


class Model(Base, TimestampMixin):
    """Model catalog - models available on backends."""

    __tablename__ = "models"
    __table_args__ = (
        UniqueConstraint("backend_id", "name", name="uq_models_backend_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    backend_id: Mapped[int] = mapped_column(Integer, ForeignKey("backends.id"), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    family: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # llama, mistral, etc.

    # Capabilities
    modality: Mapped[Modality] = mapped_column(Enum(Modality, values_callable=_enum_values), nullable=False, default=Modality.CHAT)
    # Admin override for modality (NULL = discovery heuristic wins). Set this
    # for image models on engines whose discovery cannot tell (e.g. an Ollama
    # FLUX/Klein server advertises no image capability), so the model routes
    # to /v1/images/generations instead of 404-ing as "not found".
    modality_override: Mapped[Optional[Modality]] = mapped_column(
        Enum(Modality, values_callable=_enum_values), nullable=True
    )
    context_length: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model_max_context: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    supports_multimodal: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    supports_structured_output: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    # Admin override for multimodal (NULL = auto-detect, True/False = manual)
    multimodal_override: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    # Thinking/reasoning support
    supports_thinking: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    thinking_override: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    # Tool calling support
    supports_tools: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    tools_override: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    # Earlier assistant reasoning sent back by clients: forward it to this model?
    # NULL = the fleet setting (app_config reasoning.forward_history).
    reasoning_history_override: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    # Admin-editable fields
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    model_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    huggingface_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Size and performance
    parameter_count: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)  # "7B", "70B"
    quantization: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)  # "Q4_K_M", "FP16", etc.
    vram_required_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Rich metadata from /api/show (Ollama) — NULL for vLLM models
    model_format: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)  # "gguf", etc.
    capabilities: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON array: ["completion","vision","tools"]
    embedding_length: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    head_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    layer_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    feed_forward_length: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    parent_model: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    # Admin overrides for metadata (NULL = use auto-detected, non-NULL = manual)
    context_length_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    embedding_length_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    head_count_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    layer_count_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    feed_forward_length_override: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    capabilities_override: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # JSON text
    family_override: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    parameter_count_override: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    quantization_override: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    model_format_override: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    parent_model_override: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    # State
    is_loaded: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    last_used: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Pricing (migration 095). A model is billable only when is_paid AND both
    # prices are set; otherwise it behaves exactly as a free model. Prices are
    # USD per 1,000,000 tokens. The price in force at completion is snapshotted
    # onto each paid_usage ledger row, so a later price change never distorts a
    # bill already incurred.
    is_paid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default=text("0"))
    price_per_million_prompt: Mapped[Optional[decimal.Decimal]] = mapped_column(
        Numeric(12, 6), nullable=True
    )
    price_per_million_completion: Mapped[Optional[decimal.Decimal]] = mapped_column(
        Numeric(12, 6), nullable=True
    )

    @property
    def is_billable(self) -> bool:
        """True when this model charges money: flagged paid AND both prices set."""
        return bool(
            self.is_paid
            and self.price_per_million_prompt is not None
            and self.price_per_million_completion is not None
        )

    # Relationships
    backend: Mapped["Backend"] = relationship("Backend", back_populates="models")

    __table_args__ = (
        Index("ix_models_backend_name", "backend_id", "name"),
        Index("ix_models_name", "name"),
    )


class ModelArchivedStats(Base):
    """Accumulated token/request totals for models whose requests were
    deleted by the retention system.  Metric queries add these offsets
    to live ``SUM(requests.*)`` so that model popularity charts and
    global token counts stay correct after archival.
    """

    __tablename__ = "model_archived_stats"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    archived_total_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")
    archived_request_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default="0")


# Model Description Cache
class ModelDescriptionCache(Base, TimestampMixin):
    """Cache of enriched model descriptions, keyed by model name.

    Survives model row deletion (e.g. remove_stale_models during node
    maintenance) so descriptions can be restored from cache when the
    model is rediscovered, avoiding redundant web search + LLM calls.
    """

    __tablename__ = "model_description_cache"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)


# GPU Device Models
class GPUDevice(Base, TimestampMixin):
    """Individual GPU device on a node."""

    __tablename__ = "gpu_devices"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[int] = mapped_column(Integer, ForeignKey("nodes.id"), nullable=False)
    gpu_index: Mapped[int] = mapped_column(Integer, nullable=False)

    # Static device info (updated on discovery, not every poll)
    uuid: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    pci_bus_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    compute_capability: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    memory_total_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    power_limit_watts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Relationships
    node: Mapped["Node"] = relationship("Node", back_populates="gpu_devices")
    telemetry: Mapped[List["GPUDeviceTelemetry"]] = relationship(
        "GPUDeviceTelemetry", back_populates="gpu_device", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_gpu_devices_node_index", "node_id", "gpu_index", unique=True),
    )


class GPUDeviceTelemetry(Base):
    """Per-GPU time-series telemetry snapshots."""

    __tablename__ = "gpu_device_telemetry"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    gpu_device_id: Mapped[int] = mapped_column(Integer, ForeignKey("gpu_devices.id"), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Utilization
    utilization_gpu: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    utilization_memory: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Memory
    memory_used_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    memory_free_gb: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Thermal & Power
    temperature_gpu: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    temperature_memory: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    power_draw_watts: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    fan_speed_percent: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Clocks
    clock_sm_mhz: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    clock_memory_mhz: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    gpu_device: Mapped["GPUDevice"] = relationship("GPUDevice", back_populates="telemetry")

    __table_args__ = (
        Index("ix_gpu_device_telemetry_device_time", "gpu_device_id", "timestamp"),
        # Standalone timestamp index for retention DELETE ... WHERE timestamp < cutoff
        Index("ix_gpu_device_telemetry_timestamp", "timestamp"),
    )


# Request/Response Audit Models
class Request(Base, TimestampMixin):
    """Audit log of all inference requests."""

    __tablename__ = "requests"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_uuid: Mapped[str] = mapped_column(
        String(36), unique=True, nullable=False, index=True, default=lambda: str(uuid.uuid4())
    )

    # User context
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    api_key_id: Mapped[int] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=False)

    # Request details
    endpoint: Mapped[str] = mapped_column(String(100), nullable=False)  # /v1/chat/completions
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    modality: Mapped[Modality] = mapped_column(Enum(Modality, values_callable=_enum_values), nullable=False)
    is_streaming: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Request content (stored for audit)
    messages: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # Chat messages
    prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # Completion prompt
    parameters: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # temperature, etc.
    response_format: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # structured output schema

    # Scheduling metadata
    status: Mapped[RequestStatus] = mapped_column(
        Enum(RequestStatus, values_callable=_enum_values), nullable=False, default=RequestStatus.QUEUED
    )
    backend_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("backends.id"), nullable=True)
    queue_position: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Timing
    queue_delay_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    processing_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Token counts
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tokens_estimated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Error tracking
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Client info
    client_ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="requests")
    api_key: Mapped["ApiKey"] = relationship("ApiKey", back_populates="requests")
    response: Mapped[Optional["Response"]] = relationship("Response", back_populates="request", uselist=False)
    artifacts: Mapped[List["Artifact"]] = relationship("Artifact", back_populates="request")
    scheduler_decision: Mapped[Optional["SchedulerDecision"]] = relationship(
        "SchedulerDecision", back_populates="request", uselist=False
    )

    __table_args__ = (
        Index("ix_requests_user_created", "user_id", "created_at"),
        Index("ix_requests_status", "status"),
        Index("ix_requests_model", "model"),
        Index("ix_requests_created_model_status", "created_at", "model", "status"),
        # Covering index for per-user token total aggregations on the
        # user dashboard — see migration 049.
        Index(
            "ix_requests_user_tokens_covering",
            "user_id",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
        ),
        # Covering index for favorite-models query (GROUP BY model) on
        # admin user detail page — see migration 050.
        Index("ix_requests_user_model", "user_id", "model"),
        # Covering index for monthly usage query (GROUP BY month with
        # SUM of tokens) on admin user detail page — see migration 050.
        Index(
            "ix_requests_user_created_tokens",
            "user_id",
            "created_at",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
        ),
        # Covering index for recent-IPs query — see migration 051.
        Index("ix_requests_user_created_ip", "user_id", "created_at", "client_ip"),
        # Covering index for per-API-key token totals — see migration 051.
        Index(
            "ix_requests_apikey_tokens_covering",
            "api_key_id",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
        ),
        # Covering index for status-page trend queries — see migration 052.
        Index(
            "ix_requests_created_tokens_user_covering",
            "created_at",
            "total_tokens",
            "prompt_tokens",
            "completion_tokens",
            "user_id",
        ),
    )


class Response(Base, TimestampMixin):
    """Audit log of inference responses."""

    __tablename__ = "responses"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("requests.id"), unique=True, nullable=False
    )

    # Response content
    content: Mapped[Optional[str]] = mapped_column(MEDIUMTEXT, nullable=True)  # Final aggregated response
    finish_reason: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Streaming metadata
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    first_token_time_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Structured output validation
    structured_output_valid: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    validation_errors: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)

    # Raw backend response (for debugging)
    raw_response: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)

    # Relationships
    request: Mapped["Request"] = relationship("Request", back_populates="response")


class Artifact(Base, TimestampMixin):
    """Uploaded artifacts (images, documents) linked to requests."""

    __tablename__ = "artifacts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("requests.id"), nullable=False)

    # File info
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)

    # Storage
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    sha256_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)

    # Processing info
    processed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    processing_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    request: Mapped["Request"] = relationship("Request", back_populates="artifacts")

    __table_args__ = (
        Index("ix_artifacts_request", "request_id"),
    )


class UserImage(Base, TimestampMixin):
    """User-generated images saved to gallery."""

    __tablename__ = "user_images"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)

    # Generation parameters
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    size: Mapped[str] = mapped_column(String(20), nullable=False)
    steps: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    guidance_scale: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    seed: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # Storage
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False, default="image/png")
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # Optional link to request audit trail
    request_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("requests.id"), nullable=True)

    # Relationships
    user: Mapped["User"] = relationship("User")

    __table_args__ = (
        Index("ix_user_images_user_id", "user_id"),
        Index("ix_user_images_created_at", "created_at"),
    )


# --- Video generation tables (see docs/video-generation-plan.md) ----------
# The full four-table schema is created up front (migration 066) even though
# v1 only exercises single-shot, text-to-video projects, so later phases
# (i2v, keyframes, storyboards, source clips, assembly) are additive code
# rather than a schema redo.
class VideoProject(Base, TimestampMixin):
    """A durable authored video document. In v1 every request creates a
    one-shot project so there is exactly one execution path."""

    __tablename__ = "video_projects"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)

    title: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    model: Mapped[str] = mapped_column(String(200), nullable=False)
    size: Mapped[str] = mapped_column(String(20), nullable=False)
    fps: Mapped[int] = mapped_column(Integer, nullable=False, default=24)
    quality: Mapped[VideoQuality] = mapped_column(
        Enum(VideoQuality, values_callable=_enum_values),
        nullable=False, default=VideoQuality.STANDARD,
    )
    style_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    seed_policy: Mapped[VideoSeedPolicy] = mapped_column(
        Enum(VideoSeedPolicy, values_callable=_enum_values),
        nullable=False, default=VideoSeedPolicy.FIXED,
    )
    base_seed: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    # Authoritative shot document — the same JSON the API accepts and the UI edits.
    storyboard: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    generate_audio: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")

    __table_args__ = (
        Index("ix_video_projects_user_id", "user_id"),
        Index("ix_video_projects_created_at", "created_at"),
    )


class VideoAsset(Base):
    """Any stored media: uploads, references, keyframes, shot outputs, final
    renders, and (Phase 2) user-supplied source clips."""

    __tablename__ = "video_assets"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    project_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_projects.id"), nullable=True
    )
    kind: Mapped[VideoAssetKind] = mapped_column(
        Enum(VideoAssetKind, values_callable=_enum_values), nullable=False
    )
    # Neutral vocabulary — 'entity', never 'character'/'product'.
    entity_label: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    content_type: Mapped[str] = mapped_column(String(60), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    poster_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    policy_verdict: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    __table_args__ = (
        Index("ix_video_assets_user_id", "user_id"),
        Index("ix_video_assets_project_id", "project_id"),
        Index("ix_video_assets_sha256", "sha256"),  # vision-judge result caching
    )


class VideoJob(Base, TimestampMixin):
    """A render job over a project. Claimed and driven by video_runner."""

    __tablename__ = "video_jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)  # "vid-<24hex>"
    project_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("video_projects.id"), nullable=False
    )
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    api_key_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("api_keys.id"), nullable=True
    )
    request_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("requests.id"), nullable=True
    )
    status: Mapped[VideoJobStatus] = mapped_column(
        Enum(VideoJobStatus, values_callable=_enum_values),
        nullable=False, default=VideoJobStatus.QUEUED,
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    shots_total: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    shots_done: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    priority: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    claimed_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    gpu_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_equivalent: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_asset_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_assets.id"), nullable=True
    )
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    callback_url: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    __table_args__ = (
        # THE claim-query index: ORDER BY priority DESC, id within status='queued'.
        Index("ix_video_jobs_status_priority", "status", "priority", "id"),
        Index("ix_video_jobs_user_id", "user_id"),
        Index("ix_video_jobs_created_at", "created_at"),
        Index("ix_video_jobs_heartbeat", "status", "heartbeat_at"),  # crash re-adoption
    )


class VideoShot(Base, TimestampMixin):
    """One shot within a job. v1 jobs have exactly one GENERATED shot."""

    __tablename__ = "video_shots"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_id: Mapped[int] = mapped_column(BigInteger, ForeignKey("video_jobs.id"), nullable=False)
    shot_index: Mapped[int] = mapped_column(Integer, nullable=False)
    shot_type: Mapped[VideoShotType] = mapped_column(
        Enum(VideoShotType, values_callable=_enum_values),
        nullable=False, default=VideoShotType.GENERATED,
    )
    prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # null for source shots
    seconds: Mapped[float] = mapped_column(Float, nullable=False)
    num_frames: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)  # 8k+1 for generated shots (video model frame constraint)
    transition: Mapped[VideoTransition] = mapped_column(
        Enum(VideoTransition, values_callable=_enum_values),
        nullable=False, default=VideoTransition.CUT,
    )
    transition_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    camera: Mapped[Optional[str]] = mapped_column(String(60), nullable=True)
    seed: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    first_frame_asset_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_assets.id"), nullable=True
    )
    last_frame_asset_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_assets.id"), nullable=True
    )
    # Phase 2 (source clips): the uploaded clip + its trim window.
    source_asset_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_assets.id"), nullable=True
    )
    trim_start_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trim_end_seconds: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reference_asset_ids: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    status: Mapped[VideoShotStatus] = mapped_column(
        Enum(VideoShotStatus, values_callable=_enum_values),
        nullable=False, default=VideoShotStatus.PENDING,
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    backend_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("backends.id"), nullable=True)
    backend_job_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)  # worker-side id, for resume
    output_asset_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("video_assets.id"), nullable=True
    )
    render_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        UniqueConstraint("job_id", "shot_index", name="uq_video_shots_job_index"),
        Index("ix_video_shots_status", "status"),
    )


class MeshJob(Base, TimestampMixin):
    """One image-to-mesh job: an input image in, a GLB (+ PNG preview) out.

    Claimed and driven by mesh_runner, which talks to a mesh-worker backend
    by submit/poll/fetch/cancel. Unlike video there are no projects, shots or
    asset rows: the input and outputs are files under
    ``<mesh_storage_path>/<user_id>/`` whose sizes are recorded here, and the
    per-user storage cap sums these three columns.
    """

    __tablename__ = "mesh_jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    job_uuid: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)  # "mesh-<24hex>"
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    api_key_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("api_keys.id"), nullable=True
    )
    request_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("requests.id"), nullable=True
    )
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    status: Mapped[MeshJobStatus] = mapped_column(
        Enum(MeshJobStatus, values_callable=_enum_values),
        nullable=False, default=MeshJobStatus.QUEUED,
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stage: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    priority: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Request parameters (echoed on the job object).
    seed: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    texture: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, server_default="1")
    texture_size: Mapped[int] = mapped_column(Integer, nullable=False, default=2048)
    target_faces: Mapped[int] = mapped_column(Integer, nullable=False, default=40000)
    remove_background: Mapped[str] = mapped_column(String(8), nullable=False, default="auto")
    # Per-model settings the job ran with (Admin -> Meshes), snapshotted at
    # submit so a result can be reproduced; sent to the worker as "options".
    model_options: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Files (server-generated names under the user's mesh dir) + their sizes.
    input_content_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    input_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    output_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    preview_size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    faces: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    vertices: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Runner bookkeeping (crash re-adoption by backend_job_id).
    claimed_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default="0")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    backend_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("backends.id"), nullable=True)
    backend_job_id: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    heartbeat_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    gpu_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    token_equivalent: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        # THE claim-query index: ORDER BY priority DESC, id within status='queued'.
        Index("ix_mesh_jobs_status_priority", "status", "priority", "id"),
        Index("ix_mesh_jobs_user_id", "user_id"),
        Index("ix_mesh_jobs_created_at", "created_at"),
        Index("ix_mesh_jobs_heartbeat", "status", "heartbeat_at"),  # crash re-adoption
    )


class SchedulerDecision(Base):
    """Audit log of scheduler routing decisions."""

    __tablename__ = "scheduler_decisions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("requests.id"), unique=True, nullable=False
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Decision details
    selected_backend_id: Mapped[int] = mapped_column(Integer, ForeignKey("backends.id"), nullable=False)
    candidate_backends: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # Backend IDs considered
    scores: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)  # Scores per backend

    # Fairness metrics
    user_deficit: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    user_weight: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    user_recent_usage: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Constraints
    hard_constraints_passed: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)
    hard_constraints_failed: Mapped[Optional[str]] = mapped_column(JSON, nullable=True)

    # Relationships
    request: Mapped["Request"] = relationship("Request", back_populates="scheduler_decision")


# Chat Models
class ChatConversation(Base, TimestampMixin):
    """Chat conversation for web UI."""

    __tablename__ = "chat_conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="New Chat")
    model: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Relationships
    user: Mapped["User"] = relationship("User")
    messages: Mapped[List["ChatMessage"]] = relationship(
        "ChatMessage", back_populates="conversation", cascade="all, delete-orphan",
        order_by="ChatMessage.created_at",
    )

    __table_args__ = (
        Index("ix_chat_conversations_user_updated", "user_id", "updated_at"),
    )


class ChatMessage(Base, TimestampMixin):
    """Individual message within a chat conversation."""

    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("chat_conversations.id"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)
    content: Mapped[Optional[str]] = mapped_column(MEDIUMTEXT, nullable=True)

    # Relationships
    conversation: Mapped["ChatConversation"] = relationship(
        "ChatConversation", back_populates="messages"
    )
    attachments: Mapped[List["ChatAttachment"]] = relationship(
        "ChatAttachment", back_populates="message"
    )

    __table_args__ = (
        Index("ix_chat_messages_conv_created", "conversation_id", "created_at"),
    )


class ChatAttachment(Base, TimestampMixin):
    """File attachment for a chat message."""

    __tablename__ = "chat_attachments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    message_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("chat_messages.id"), nullable=True
    )
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    is_image: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    storage_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    thumbnail_path: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    extracted_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Relationships
    message: Mapped[Optional["ChatMessage"]] = relationship(
        "ChatMessage", back_populates="attachments"
    )

    __table_args__ = (
        Index("ix_chat_attachments_message", "message_id"),
        Index("ix_chat_attachments_user_created", "user_id", "created_at"),
    )


# Blog Models
class BlogPost(Base, TimestampMixin, SoftDeleteMixin):
    """Blog post model."""

    __tablename__ = "blog_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    slug: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    content: Mapped[str] = mapped_column(MEDIUMTEXT, nullable=False)
    excerpt: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    # Nullable: user deletion detaches the reference, keeping the post.
    author_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    is_published: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    published_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Public mindrouter.ai site publishing: selective, opt-in, and independent
    # of is_published. A post reaches mindrouter.ai only when explicitly
    # selected; the publisher (services/website_publisher.py) commits it to the
    # mindrouter-website repo and records the commit sha here.
    website_published: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    website_published_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    website_commit_sha: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # Relationships
    author: Mapped[Optional["User"]] = relationship("User")


class EmailStatus(str, PyEnum):
    """Email send status."""
    PENDING = "pending"
    SENDING = "sending"
    COMPLETED = "completed"
    FAILED = "failed"


class EmailLog(Base):
    """Audit log of sent emails."""

    __tablename__ = "email_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    subject: Mapped[str] = mapped_column(String(500), nullable=False)
    body_preview: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    recipient_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    success_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    fail_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    # Nullable: user deletion detaches the reference, keeping the log row.
    sent_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    blog_post_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("blog_posts.id"), nullable=True)
    # Who it went to: "all" or "direct" (see crud.EMAIL_AUDIENCES). NULL on rows from before migration 088.
    audience: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    status: Mapped[EmailStatus] = mapped_column(
        Enum(EmailStatus, values_callable=_enum_values), nullable=False, server_default="pending"
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    sender: Mapped[Optional["User"]] = relationship("User", foreign_keys=[sent_by])
    blog_post: Mapped[Optional["BlogPost"]] = relationship("BlogPost")


class AdminAuditLog(Base):
    """Persistent audit log of admin actions."""

    __tablename__ = "admin_audit_log"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # Nullable: audit rows outlive their actor (retained permanently);
    # user deletion detaches the reference instead of dropping the row.
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    entity_type: Mapped[str] = mapped_column(String(50), nullable=False)
    entity_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    before_value: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    after_value: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[user_id])

    __table_args__ = (
        Index("ix_admin_audit_timestamp", "timestamp"),
        Index("ix_admin_audit_user_time", "user_id", "timestamp"),
        Index("ix_admin_audit_entity", "entity_type", "entity_id"),
        Index("ix_admin_audit_action", "action"),
    )


class DeviceLinkRequestStatus(str, PyEnum):
    """Device link request status types."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"


class DeviceLinkRequest(Base, TimestampMixin):
    """Request to link a device (CLI, desktop) to a user account.

    Mirrors ServiceKeyRequest but for device linking: the client requests access,
    the user approves from the dashboard, and the client then claims its API
    key once. The key is created at claim time, so no plaintext is ever stored.
    """

    __tablename__ = "device_link_requests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    # Device identification (self-reported by client)
    device_name: Mapped[str] = mapped_column(String(200), nullable=False)
    platform: Mapped[str] = mapped_column(String(50), nullable=False)
    client_version: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # Request metadata
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)

    # Approval token (used in URL and for polling)
    approval_token: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)

    # Status
    status: Mapped[DeviceLinkRequestStatus] = mapped_column(
        Enum(DeviceLinkRequestStatus, values_callable=_enum_values),
        nullable=False,
        default=DeviceLinkRequestStatus.PENDING,
    )

    # Expiration (1 hour TTL)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    # User review
    reviewed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Issued credential
    api_key_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=True)

    # Relationships
    user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[user_id])
    api_key: Mapped[Optional["ApiKey"]] = relationship("ApiKey")

    __table_args__ = (
        Index("ix_device_link_requests_status", "status"),
        Index("ix_device_link_requests_token", "approval_token"),
    )


class AllowedDeviceApp(Base, TimestampMixin):
    """Application allowed to request device links.

    Admin-managed allowlist. While the table is empty any client may request a
    link; once it has a row, every request must name an active app_slug.
    """

    __tablename__ = "allowed_device_apps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    app_slug: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    app_name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)

    __table_args__ = (
        Index("ix_allowed_device_apps_active", "is_active"),
    )


class DlpSeverity(str, PyEnum):
    """DLP alert severity levels."""
    MINOR = "minor"
    MODERATE = "moderate"
    MAJOR = "major"


class DlpAlert(Base):
    """DLP (Data Loss Prevention) alert for sensitive data detected in requests."""

    __tablename__ = "dlp_alerts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    request_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("requests.id"), nullable=True)
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    severity: Mapped[str] = mapped_column(String(20), nullable=False)
    scanner: Mapped[str] = mapped_column(String(20), nullable=False)
    categories: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    entities: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    scan_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    scanned_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("0"))
    acknowledged_by: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[user_id])
    request: Mapped[Optional["Request"]] = relationship("Request", foreign_keys=[request_id])
    acknowledger: Mapped[Optional["User"]] = relationship("User", foreign_keys=[acknowledged_by])

    __table_args__ = (
        Index("ix_dlp_alerts_severity", "severity"),
        Index("ix_dlp_alerts_user_time", "user_id", "scanned_at"),
        Index("ix_dlp_alerts_request", "request_id"),
        Index("ix_dlp_alerts_scanner", "scanner"),
        # Serves the retention sweep, which filters on scanned_at alone.
        Index("ix_dlp_alerts_scanned_at", "scanned_at"),
    )


class RegistryMeta(Base):
    """Single-row table tracking registry mutation version for cross-worker sync."""

    __tablename__ = "registry_meta"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, server_default="1")


class AppConfig(Base, TimestampMixin):
    """Key-value application configuration stored in the database."""

    __tablename__ = "app_config"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)  # JSON-encoded
    description: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)


class ModelAlias(Base, TimestampMixin):
    """Named alias that maps to a real model name (e.g. default-llm -> qwen3.5-122b)."""

    __tablename__ = "model_aliases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alias_name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False, index=True)
    target_model: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


class StoredResponseStatus(str, PyEnum):
    """OpenAI Responses API response status."""
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    CANCELLED = "cancelled"


class StoredResponse(Base, TimestampMixin):
    """Server-side stored Responses API response (store=true / previous_response_id).

    Rows hold only the request's own delta input items plus its output
    items; previous_response_id chains are reconstructed by walking the
    chain at request time.  previous_response_id is deliberately NOT a
    self-FK: retention deletes oldest rows first, and a missing parent
    surfaces as the API-level previous_response_not_found error, which
    matches OpenAI semantics.
    """

    __tablename__ = "stored_responses"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    # Public id returned to clients (mirrors requests.request_uuid pattern)
    response_id: Mapped[str] = mapped_column(
        String(80), unique=True, nullable=False, index=True,
        default=lambda: f"resp_{uuid.uuid4().hex}",
    )

    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    api_key_id: Mapped[int] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=False)
    # Optional audit-trail link
    request_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("requests.id"), nullable=True
    )

    model: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[StoredResponseStatus] = mapped_column(
        Enum(StoredResponseStatus, values_callable=_enum_values),
        nullable=False, default=StoredResponseStatus.IN_PROGRESS,
    )

    previous_response_id: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)

    # Responses API payloads (sa.JSON == LONGTEXT on MariaDB)
    input_items: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    output_items: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    instructions: Mapped[Optional[str]] = mapped_column(MEDIUMTEXT, nullable=True)
    parameters: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    usage: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    # Server-created image-offload map: JSON-pointer-ish item path ->
    # relative filename under this row's artifact directory.  Never
    # derived from client-supplied strings (security: offload refs must
    # not be forgeable via input).
    offloaded_images: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    user: Mapped["User"] = relationship("User")
    api_key: Mapped["ApiKey"] = relationship("ApiKey")

    __table_args__ = (
        Index("ix_stored_responses_user_created", "user_id", "created_at"),
        # Standalone timestamp index for retention DELETE ... WHERE created_at < cutoff
        Index("ix_stored_responses_created_at", "created_at"),
        Index("ix_stored_responses_prev", "previous_response_id"),
    )


class Conversation(Base, TimestampMixin):
    """OpenAI Conversations API conversation (conv_* objects).

    Durable, user-owned conversation state.  Items live in
    conversation_items; deleting a conversation deletes its items
    (application-managed so offloaded artifacts are cleaned up too).
    """

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(80), unique=True, nullable=False, index=True,
        default=lambda: f"conv_{uuid.uuid4().hex}",
    )

    user_id: Mapped[int] = mapped_column(Integer, ForeignKey("users.id"), nullable=False)
    api_key_id: Mapped[int] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=False)

    # Attribute name avoids SQLAlchemy's reserved Base.metadata;
    # column name matches the wire field.
    meta: Mapped[Optional[dict]] = mapped_column("metadata", JSON, nullable=True)

    user: Mapped["User"] = relationship("User")

    __table_args__ = (
        Index("ix_conversations_user_created", "user_id", "created_at"),
        # Standalone index for retention DELETE ... WHERE updated_at < cutoff
        Index("ix_conversations_updated_at", "updated_at"),
    )


class ConversationItem(Base, TimestampMixin):
    """One item in a conversation (message / function_call / ... as
    Responses API item JSON).  The BigInteger PK provides append order."""

    __tablename__ = "conversation_items"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    conversation_pk: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("conversations.id"), nullable=False
    )
    # Public item id (msg_/fc_/rs_/item_ prefix), unique per conversation
    item_id: Mapped[str] = mapped_column(String(80), nullable=False)

    item: Mapped[dict] = mapped_column(JSON, nullable=False)
    # Server-created image-offload map (see StoredResponse.offloaded_images)
    offloaded_images: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    __table_args__ = (
        UniqueConstraint("conversation_pk", "item_id", name="uq_conversation_items_conv_item"),
        Index("ix_conversation_items_conv", "conversation_pk", "id"),
    )


class WebSearchStatus(str, PyEnum):
    """Outcome of one web-search attempt."""

    SUCCESS = "success"
    ERROR = "error"
    # Withheld by pre-send DLP screening — nothing was sent to the provider,
    # which is why request_url and http_status are NULL on such a row.
    BLOCKED = "blocked"


class WebSearchSource(str, PyEnum):
    """Which MindRouter surface issued the search.

    A first-class dimension, not free text: the audit filter offers these and
    an unknown value would silently disappear from the dropdown.
    """

    SEARCH_API = "search_api"            # POST /v1/search, /api/search
    RESPONSES_API = "responses_api"      # the Responses API web_search tool
    MCP = "mcp"                          # the MCP server's search tool
    CHAT_UI = "chat_ui"                  # dashboard chat auto-search
    ADMIN_TEST = "admin_test"            # Admin -> Search "test query"
    MODEL_ENRICHMENT = "model_enrichment"  # catalog enrichment lookups
    OTHER = "other"


class WebSearchLog(Base):
    """One outbound web-search provider call — a first-class audit entity.

    Distinct from `requests` on purpose: a search is an outbound call to a
    THIRD PARTY, and what an auditor needs to see (which provider, what left
    the building, what came back, which HTTP code) has no counterpart in an
    inference request row. Attaching it to `requests` would also lose every
    search that has no request behind it (admin test, catalog enrichment).

    `request_id` links back to the inference request that triggered the search
    when there is one, so the audit log can pivot between the two.
    """

    __tablename__ = "web_search_logs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    # Stable public id for deep links, mirroring requests.request_uuid.
    search_uuid: Mapped[str] = mapped_column(
        String(36), unique=True, nullable=False, default=lambda: str(uuid.uuid4())
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # --- Who / where from -------------------------------------------------
    source: Mapped[str] = mapped_column(String(32), nullable=False)
    user_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("users.id"), nullable=True)
    api_key_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("api_keys.id"), nullable=True)
    # The inference request that triggered this search, when there was one.
    request_id: Mapped[Optional[int]] = mapped_column(BigInteger, ForeignKey("requests.id"), nullable=True)
    client_ip: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)

    # --- What was asked ---------------------------------------------------
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    # The OUTBOUND query: exactly what was sent to the provider. When DLP
    # screening redacted it, this is the masked form — so the log records what
    # actually left the building, not what the caller typed.
    query: Mapped[str] = mapped_column(Text, nullable=False)
    # What the caller submitted, before screening. Populated only when it
    # differs from `query` (i.e. screening changed or refused it) and only when
    # search.audit.store_original_query is on.
    query_original: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    max_results: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    request_url: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    # Exactly what was sent, with credentials redacted (see search/audit.py).
    request_params: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    request_headers: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # --- What came back ---------------------------------------------------
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    http_status: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    result_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    # Normalized results (title/url/snippet/...) as the caller received them.
    results: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    # The provider's verbatim response body, capped by search.audit.max_body_chars.
    response_body: Mapped[Optional[str]] = mapped_column(MEDIUMTEXT, nullable=True)
    response_truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("0"))
    # Response headers worth keeping (rate limits, request id) + provider meta.
    response_meta: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # --- Failure detail ---------------------------------------------------
    error_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Pre-send DLP screening (dlp.websearch.*) --------------------------
    # NULL when screening was off for this call; otherwise none / redacted /
    # blocked.  Indexed because "show me everything DLP stopped" is the
    # question this feature exists to answer.
    dlp_action: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    # Severities, categories, MASKED evidence, degraded flag and reason. Masked,
    # never verbatim: an audit row is metadata about sensitive data, not a
    # second copy of the thing the screening just refused to send.
    dlp_detail: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    user: Mapped[Optional["User"]] = relationship("User", foreign_keys=[user_id])
    request: Mapped[Optional["Request"]] = relationship("Request", foreign_keys=[request_id])

    __table_args__ = (
        # The audit list is "newest first, optionally filtered" — every index
        # here leads with the filter column and ends on created_at so the sort
        # is served by the index rather than a filesort.
        Index("ix_web_search_logs_created_at", "created_at"),
        Index("ix_web_search_logs_provider_time", "provider", "created_at"),
        Index("ix_web_search_logs_status_time", "status", "created_at"),
        Index("ix_web_search_logs_source_time", "source", "created_at"),
        Index("ix_web_search_logs_user_time", "user_id", "created_at"),
        Index("ix_web_search_logs_http_status", "http_status"),
        Index("ix_web_search_logs_request", "request_id"),
        Index("ix_web_search_logs_dlp_action", "dlp_action", "created_at"),
    )
