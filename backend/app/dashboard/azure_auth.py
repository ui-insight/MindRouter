############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# azure_auth.py: Azure AD OAuth2 SSO routes
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Azure AD OAuth2 SSO authentication for MindRouter."""

import logging
import secrets
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urlencode

logger = logging.getLogger(__name__)

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse
from itsdangerous import URLSafeTimedSerializer
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.db import crud
from backend.app.db.models import UserRole
from backend.app.db.session import get_async_db
from backend.app.settings import get_settings

azure_router = APIRouter(tags=["azure-auth"])

# Azure AD endpoints
AZURE_AUTHORIZE_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize"
AZURE_TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
GRAPH_ME_URL = "https://graph.microsoft.com/v1.0/me"

# Scopes for Azure AD
AZURE_SCOPES = "openid profile email User.Read"


def _get_serializer() -> URLSafeTimedSerializer:
    """Get a timed serializer for CSRF state and session cookies."""
    settings = get_settings()
    return URLSafeTimedSerializer(settings.secret_key)


def _map_job_title_to_group(job_title: Optional[str]) -> str:
    """Map Azure AD jobTitle to MindRouter group name."""
    settings = get_settings()
    if not job_title:
        return settings.azure_ad_default_group

    title_lower = job_title.lower()
    if "student" in title_lower:
        return "students"
    elif "faculty" in title_lower or "professor" in title_lower:
        return "faculty"
    elif "staff" in title_lower:
        return "staff"
    return settings.azure_ad_default_group


def _roles_from_id_token(id_token: Optional[str]) -> Optional[list]:
    """Read the `roles` claim (Entra application roles) from an id_token.

    The token arrives straight from the token endpoint over TLS in response to
    MindRouter's own client-authenticated request — the same trust basis as
    sso/oidc.py's _decode_id_token_claims, which is documented safe there.
    Only the group-classification mapping is decided from these values; if the
    registration defines no App Roles the claim is absent and classification
    falls back to jobTitle exactly as before. Never relax
    security/entra_tokens.py's roles-refusal on the strength of this: that
    module verifies tokens a THIRD PARTY forwards, where a `roles` claim marks
    an access token, not a sign-in assertion.
    """
    if not id_token:
        return None
    import base64
    import json as _json

    try:
        payload = id_token.split(".")[1]
        payload += "=" * (-len(payload) % 4)  # restore base64url padding
        decoded = _json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return None
    if not isinstance(decoded, dict):
        return None
    roles = decoded.get("roles")
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, list):
        return None
    return [r for r in roles if isinstance(r, str) and r]


def _parse_app_role_group_map(raw: Optional[str]) -> dict:
    """Parse AZURE_AD_APP_ROLE_GROUP_MAP into {role: group}.

    Format: "role1=group1;role2=group2" — pairs separated by ';', role and
    group separated by '='. Both sides are trimmed and lowercased. Malformed
    pairs are skipped (logged once at debug) rather than failing the login:
    a typo in one mapping must not take down sign-in for everyone.
    """
    if not raw:
        return {}
    mapping: dict = {}
    for pair in raw.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            logger.debug("azure_app_role_map_pair_skipped pair=%r", pair)
            continue
        role, _, group = pair.partition("=")
        role = role.strip().lower()
        group = group.strip().lower()
        if not role or not group:
            logger.debug("azure_app_role_map_pair_skipped pair=%r", pair)
            continue
        mapping[role] = group
    return mapping


def _map_app_roles_to_group(app_roles: Optional[list]) -> Optional[str]:
    """Map Entra application roles to a MindRouter group name, or None.

    Exact, case-insensitive matching against AZURE_AD_APP_ROLE_GROUP_MAP —
    NOT substring guessing like jobTitle. Role names are arbitrary strings
    the operator defines in Entra ("ai.faculty", "research-staff", ...), so
    a substring rule would silently mis-map them; the env var exists precisely
    so the operator states the mapping. First configured role that matches
    wins (mapping order, not role order, decides when several match).
    Returns None when nothing is configured or nothing matches, so the caller
    falls through to jobTitle and then the default group.
    """
    if not app_roles:
        return None
    mapping = _parse_app_role_group_map(get_settings().azure_ad_app_role_group_map)
    if not mapping:
        return None
    for role in app_roles:
        if not isinstance(role, str):
            continue
        group = mapping.get(role.strip().lower())
        if group:
            return group
    return None


def _resolve_group_from_directory(
    app_roles: Optional[list], job_title: Optional[str]
) -> str:
    """Decide a MindRouter group name from the directory signals at hand.

    Precedence: Entra application roles (when AZURE_AD_APP_ROLE_GROUP_MAP is
    configured and a role matches) beat jobTitle, which beats the default
    group. Roles are an explicit assignment in Entra; jobTitle is an inferred
    attribute — the explicit one wins, consistent with the rule that a
    deliberate placement outranks an inferred one.
    """
    mapped = _map_app_roles_to_group(app_roles)
    if mapped:
        return mapped
    return _map_job_title_to_group(job_title)


def _map_group_to_role(group_name: str) -> UserRole:
    """Map group name to UserRole enum."""
    mapping = {
        "students": UserRole.STUDENT,
        "faculty": UserRole.FACULTY,
        "staff": UserRole.STAFF,
        "admin": UserRole.ADMIN,
    }
    return mapping.get(group_name, UserRole.STUDENT)


@azure_router.get("/login/azure")
async def azure_login(request: Request):
    """Redirect to Azure AD authorization endpoint."""
    settings = get_settings()
    if not settings.azure_ad_enabled:
        return RedirectResponse(url="/login?error=Azure+AD+SSO+is+not+configured", status_code=302)

    # Generate CSRF state token
    state = secrets.token_urlsafe(32)
    serializer = _get_serializer()
    signed_state = serializer.dumps(state)

    params = {
        "client_id": settings.azure_ad_client_id,
        "response_type": "code",
        "redirect_uri": settings.azure_ad_redirect_uri,
        "response_mode": "query",
        "scope": AZURE_SCOPES,
        "state": signed_state,
    }

    authorize_url = AZURE_AUTHORIZE_URL.format(tenant=settings.azure_ad_tenant_id)
    redirect_url = f"{authorize_url}?{urlencode(params)}"

    response = RedirectResponse(url=redirect_url, status_code=302)
    # Store state in cookie for validation on callback. SameSite=None (never
    # Lax): the return hop from Entra/MSAL is cross-site and browsers withhold
    # Lax state cookies on non-GET returns or behind an SSO intermediary,
    # which would fail state validation and bounce the user to /login. See
    # sso/base.py::set_state_cookie.
    from backend.app.dashboard.sso.base import set_state_cookie

    set_state_cookie(response, "azure_oauth_state", signed_state)
    return response


@azure_router.get("/login/azure/authorized")
async def azure_callback(
    request: Request,
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    error_description: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """Handle Azure AD OAuth2 callback."""
    settings = get_settings()

    # Check for Azure AD error response
    if error:
        return RedirectResponse(
            url=f"/login?error=Azure+login+failed:+{error_description or error}",
            status_code=302,
        )

    if not code or not state:
        return RedirectResponse(url="/login?error=Invalid+callback+parameters", status_code=302)

    # Validate CSRF state
    cookie_state = request.cookies.get("azure_oauth_state")
    if not cookie_state or cookie_state != state:
        return RedirectResponse(url="/login?error=Invalid+state+parameter", status_code=302)

    # Verify the state hasn't expired (10 minutes)
    serializer = _get_serializer()
    try:
        serializer.loads(state, max_age=600)
    except Exception:
        return RedirectResponse(url="/login?error=State+token+expired", status_code=302)

    # Exchange authorization code for tokens
    token_url = AZURE_TOKEN_URL.format(tenant=settings.azure_ad_tenant_id)
    token_data = {
        "client_id": settings.azure_ad_client_id,
        "client_secret": settings.azure_ad_client_secret,
        "code": code,
        "redirect_uri": settings.azure_ad_redirect_uri,
        "grant_type": "authorization_code",
        "scope": AZURE_SCOPES,
    }

    async with httpx.AsyncClient() as client:
        token_response = await client.post(token_url, data=token_data)
        if token_response.status_code != 200:
            return RedirectResponse(
                url="/login?error=Failed+to+exchange+authorization+code",
                status_code=302,
            )

        tokens = token_response.json()
        access_token = tokens.get("access_token")
        if not access_token:
            return RedirectResponse(
                url="/login?error=No+access+token+received", status_code=302
            )

        # The id_token may carry the `roles` claim (Entra application roles)
        # when MindRouter's own app registration defines App Roles. Read it
        # for group classification. This token arrives straight from the token
        # endpoint over TLS in response to MindRouter's own client-authenticated
        # request — the same trust precedent as sso/oidc.py's
        # _decode_id_token_claims (documented safe there). It is NOT
        # attacker-supplied, unlike the tokens security/entra_tokens.py
        # verifies for registered apps, whose roles-refusal must stay intact.
        app_roles = _roles_from_id_token(tokens.get("id_token"))

        # Fetch user profile from Microsoft Graph
        graph_response = await client.get(
            GRAPH_ME_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if graph_response.status_code != 200:
            return RedirectResponse(
                url="/login?error=Failed+to+fetch+user+profile", status_code=302
            )

        profile = graph_response.json()
        if app_roles:
            profile["appRoles"] = app_roles

    # Log only the minimal claims the login flow uses — never the full Graph
    # /me object, which carries phone, job title, office location and other
    # PII. INFO-level SSO logs are long-lived, so keep them to identifier +
    # email only.
    logger.info(
        "Azure AD login oid=%s email=%s",
        profile.get("id"),
        profile.get("mail") or profile.get("userPrincipalName"),
    )

    # JIT provision or update user
    user = await find_or_create_azure_user(db, profile)
    if not user:
        return RedirectResponse(
            url="/login?error=Failed+to+provision+user+account", status_code=302
        )

    if not user.is_active:
        return RedirectResponse(
            url="/login?error=Account+is+inactive", status_code=302
        )

    await db.commit()

    # Set signed session cookie and redirect to dashboard (or agreement)
    from backend.app.dashboard.routes import set_session_cookie, _needs_agreement

    target = "/dashboard/agreement" if await _needs_agreement(db, user) else "/dashboard"
    response = RedirectResponse(url=target, status_code=302)
    set_session_cookie(response, user.id)
    # Clear the OAuth state cookie (SameSite=None + Secure, matching how it was
    # set — a plain delete_cookie would emit no Secure flag).
    from backend.app.dashboard.sso.base import delete_state_cookie

    delete_state_cookie(response, "azure_oauth_state")
    return response


async def find_or_create_azure_user(
    db: AsyncSession,
    profile: dict,
    direct: bool = True,
):
    """Find or create a user from Azure AD profile (JIT provisioning).

    Profile fields from Microsoft Graph /me:
    - id: Azure AD object ID (OID)
    - displayName: Full name
    - mail: Email address
    - userPrincipalName: UPN (fallback for email)
    - jobTitle: Job title (used to map to group)
    - department: Department name
    - officeLocation: Office/college location
    - appRoles: optional list of Entra application roles (the token's `roles`
      claim). When AZURE_AD_APP_ROLE_GROUP_MAP is configured, a matching role
      decides the group ahead of jobTitle.

    ``direct`` says whether a person is signing in to MindRouter itself (the
    web sign-in, the default) or a registered app is provisioning the account
    on their behalf (``direct=False``). Only a direct sign-in stamps
    ``last_direct_login_at``, which is what separates people who use
    MindRouter from accounts that exist only through an app.
    """
    azure_oid = profile.get("id")
    email = profile.get("mail") or profile.get("userPrincipalName")
    display_name = profile.get("displayName")
    job_title = profile.get("jobTitle")
    department = profile.get("department")
    college = profile.get("officeLocation")
    app_roles = profile.get("appRoles")

    if not azure_oid or not email:
        return None

    email = email.lower()

    # 1. Look up by azure_oid first
    user = await crud.get_user_by_azure_oid(db, azure_oid)

    # 2. Fallback: link a pre-existing account by email — but only one that no
    #    identity provider has claimed yet. Email is an IdP-supplied attribute,
    #    not proof of ownership, so without this guard an Azure-asserted address
    #    could adopt an account already bound to another provider (or to a
    #    different Azure object id). Mirrors find_or_create_sso_user() in sso/base.py.
    if not user:
        candidate = await crud.get_user_by_email(db, email)
        if candidate is not None:
            if candidate.azure_oid or candidate.sso_provider:
                logger.warning(
                    "sso_email_link_refused provider=azure email=%s reason=%s",
                    email,
                    "account already bound to another identity provider",
                )
                return None
            user = candidate

    if user:
        # Update existing user with latest Azure AD info
        if not user.azure_oid:
            user.azure_oid = azure_oid
        if display_name:
            user.full_name = display_name
        if department:
            user.department = department
        if college:
            user.college = college

        # Settle the group for accounts provisioned WITHOUT a directory
        # attribute — a registered app provisions from an id_token, which
        # carries neither jobTitle nor app roles, so those users land in the
        # default group. This sign-in is the first point where Graph data
        # (jobTitle) and the id_token's roles claim are available. Groups are
        # otherwise never re-evaluated, and deliberately so: this runs only
        # for accounts explicitly marked unclassified, never for anyone else.
        #
        # NEVER out of a privileged group. jobTitle maps to exactly four names
        # and "admin" is not among them, and neither is an app role that maps
        # to a privileged group unless the operator configured one — so an
        # administrator who reached MindRouter through an app first would be
        # demoted here on their first direct sign-in, silently, since losing
        # admin produces no error, only 403s later. A deliberate placement
        # outranks an inferred one.
        current_group = user.group
        privileged = bool(
            current_group
            and (current_group.is_admin or current_group.has_admin_read)
        )
        # Reclassify when EITHER directory signal is present: an app role
        # (mapped through AZURE_AD_APP_ROLE_GROUP_MAP) or a jobTitle. The
        # resolver applies the precedence — roles beat jobTitle, then the
        # default group — so a mapped role that resolves to the default group
        # still settles the flag rather than leaving the account unclassified.
        directory_signal = bool(app_roles) or bool(job_title)
        if not getattr(user, "group_classified", True) and directory_signal and not privileged:
            mapped_name = _resolve_group_from_directory(app_roles, job_title)
            mapped = await crud.get_group_by_name(db, mapped_name)
            if mapped:
                previous = user.group_id
                user.group_id = mapped.id
                user.role = _map_group_to_role(mapped_name)
                user.group_classified = True
                # RPM is the one limit that is NOT read from the group at
                # request time — it is copied into the user's quota row when
                # the account is created. Without this the reclassification is
                # two-thirds applied and the remaining third is invisible.
                quota = await crud.get_user_quota(db, user.id)
                if quota is not None and mapped.rpm_limit is not None:
                    quota.rpm_limit = mapped.rpm_limit
                logger.info(
                    "user_group_classified user_id=%s from_group=%s to_group=%s"
                    " job_title=%s app_roles=%s rpm_limit=%s",
                    user.id, previous, mapped_name, job_title, app_roles,
                    mapped.rpm_limit,
                )
        elif not getattr(user, "group_classified", True) and privileged:
            # Settle the flag so this never fires later, and record why.
            user.group_classified = True
            logger.info(
                "user_group_classification_skipped user_id=%s group_id=%s"
                " reason=%s",
                user.id, user.group_id, "privileged group set deliberately",
            )

        user.last_login_at = datetime.now(timezone.utc)
        if direct:
            user.last_direct_login_at = user.last_login_at
        await db.flush()
        return user

    # 3. Create new user via JIT provisioning
    group_name = _resolve_group_from_directory(app_roles, job_title)
    group = await crud.get_group_by_name(db, group_name)

    # Fallback to "other" group if mapped group doesn't exist
    if not group:
        settings = get_settings()
        group = await crud.get_group_by_name(db, settings.azure_ad_default_group)
    if group is None:
        # users.group_id is NOT NULL (migration 009): provisioning without
        # a group would raise IntegrityError and surface as a bare 500 at
        # the callback.  Refuse cleanly — the caller redirects to /login.
        # NOTE: this module uses stdlib logging (%-style), not structlog —
        # keyword fields here would raise TypeError inside the guard.
        logger.error(
            "sso_default_group_missing provider=azure group=%s"
            " (create the group or fix AZURE_AD_DEFAULT_GROUP)",
            get_settings().azure_ad_default_group,
        )
        return None

    role = _map_group_to_role(group_name)

    # Use email prefix as username
    username = email.split("@")[0]
    # Handle potential username conflicts
    existing = await crud.get_user_by_username(db, username)
    if existing:
        username = f"{username}_{azure_oid[:8]}"

    user = await crud.create_user(
        db=db,
        username=username,
        email=email,
        password_hash=None,
        role=role,
        full_name=display_name,
        group_id=group.id,
        college=college,
        department=department,
    )
    user.azure_oid = azure_oid
    user.last_login_at = datetime.now(timezone.utc)
    if direct:
        user.last_direct_login_at = user.last_login_at
    await db.flush()

    # Create quota from group defaults
    await crud.create_quota(
        db=db,
        user_id=user.id,
        rpm_limit=group.rpm_limit,
    )

    return user
