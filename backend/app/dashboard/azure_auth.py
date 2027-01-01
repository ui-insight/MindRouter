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

import asyncio
import base64
import json
import logging
import re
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

from backend.app.core.group_assignment import (
    ENTRA,
    KIND_GROUP,
    KIND_ROLE,
    SET_BY_DEFAULT,
    SET_BY_JOB_TITLE,
    Assignment,
    Decision,
)
from backend.app.db import crud
from backend.app.db.models import UserRole
from backend.app.db.session import get_async_db
from backend.app.services import group_assignment
from backend.app.settings import get_settings

azure_router = APIRouter(tags=["azure-auth"])

# Azure AD endpoints
AZURE_AUTHORIZE_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize"
AZURE_TOKEN_URL = "https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
GRAPH_ME_URL = "https://graph.microsoft.com/v1.0/me"

# Scopes for Azure AD
AZURE_SCOPES = "openid profile email User.Read"


# Which of these groups is the signed-in person a member of, nested groups
# included? The delegated permission User.Read, which the sign-in has anyway, is
# enough, and only the groups that have a rule are asked about.
GRAPH_MEMBER_URL = "https://graph.microsoft.com/v1.0/me/checkMemberGroups"
GROUP_LOOKUP_SECONDS = 5  # for everything together; a sign-in does not wait longer


class _LookupFailed(Exception):
    """Entra's answer about groups is unknown; the text is for administrators."""


def _roles_from_id_token(id_token: Optional[str]) -> Optional[list[str]]:
    """The Entra app roles of the person who signs in: the `roles` claim.

    An empty list means "has no role"; None means the token is missing or
    unreadable, which must not be taken for the same thing.

    The signature is not checked, because the token comes straight from the
    token endpoint over TLS in answer to MindRouter's own authenticated
    request, as in sso/oidc.py's _decode_id_token_claims. That does not hold
    for tokens a registered app forwards: security/entra_tokens.py verifies
    those and refuses any with a `roles` claim. Do not relax it because of this.
    """
    try:
        payload = id_token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        roles = claims.get("roles", [])
    except Exception:
        return None
    if isinstance(roles, str):
        roles = [roles]
    if not isinstance(roles, list):
        return None
    return [r for r in roles if isinstance(r, str)]


async def _member_groups(client: httpx.AsyncClient, access_token: str, ids: list[str]) -> tuple[set[str], list[str]]:
    """Which of ``ids`` the person belongs to, and which ids Entra refuses.

    One id Entra does not accept can make it refuse the whole question, which
    would stop every rule. So after a 400 or 404 each id is asked about alone.
    """
    async def ask(some: list[str]) -> Optional[set[str]]:
        response = await client.post(
            GRAPH_MEMBER_URL, json={"groupIds": some}, headers={"Authorization": f"Bearer {access_token}"}
        )
        if response.status_code in (400, 404):
            return None
        if response.status_code in (401, 403):
            raise _LookupFailed(
                f"Entra refused the question (HTTP {response.status_code}). An Entra administrator must allow "
                "the permission User.Read for MindRouter."
            )
        if response.status_code != 200:
            raise _LookupFailed(f"Entra answered with HTTP {response.status_code}.")
        try:
            return {str(v).lower() for v in response.json()["value"]}
        except (ValueError, KeyError, TypeError):
            raise _LookupFailed("Entra's answer could not be read.") from None

    answer = await ask(ids)
    if answer is not None:
        return answer, []
    answers = await asyncio.gather(*(ask([i]) for i in ids)) if len(ids) > 1 else [None]
    refused = [i for i, a in zip(ids, answers) if a is None]
    if len(refused) == len(ids):
        raise _LookupFailed("Entra accepted none of the group IDs in the rules. Check them.")
    return set().union(*(a for a in answers if a)), refused


async def _fitting_rules(
    client: httpx.AsyncClient, access_token: str, id_token: Optional[str], assignment: Assignment
) -> tuple[Optional[set[str]], list[str], Optional[str]]:
    """Keys of the rules that fit the person who signs in, keys of the rules
    whose group id Entra refuses, and what went wrong.

    The fitting keys are None when any other part of the answer is missing:
    with the first fitting rule deciding, half an answer could pick the wrong
    group. Never raises: trouble with groups must not keep anybody from
    signing in.
    """
    fitting: set[str] = set()
    refused: list[str] = []
    problem = None
    try:
        wanted_roles = {r.value: r.key for r in assignment.rules if r.kind == KIND_ROLE}
        if wanted_roles:
            roles = _roles_from_id_token(id_token)
            if roles is None:
                raise _LookupFailed("The sign-in token from Entra could not be read.")
            fitting.update(wanted_roles[role] for role in roles if role in wanted_roles)
        wanted_groups = {r.value: r for r in assignment.rules if r.kind == KIND_GROUP}
        if wanted_groups:
            member_of, refused_ids = await asyncio.wait_for(
                _member_groups(client, access_token, list(wanted_groups)), GROUP_LOOKUP_SECONDS
            )
            fitting.update(wanted_groups[i].key for i in member_of if i in wanted_groups)
            if refused_ids:
                refused = [wanted_groups[i].key for i in refused_ids]
                names = ", ".join(wanted_groups[i].label or i for i in refused_ids)
                problem = (
                    f"Entra does not accept the group ID of: {names}. Correct or delete the rule. Until then it "
                    "counts for each person as it did the last time. The other rules work."
                )
        return fitting, refused, problem
    except _LookupFailed as exc:
        problem = str(exc)
    except (asyncio.TimeoutError, httpx.TimeoutException):
        problem = f"Entra did not answer within {GROUP_LOOKUP_SECONDS} seconds."
    except Exception as exc:
        problem = f"Entra could not be asked ({type(exc).__name__})."
    logger.warning("group_lookup_failed provider=azure reason=%s", problem)
    return None, [], f"{problem} Nobody is moved without an answer."


def _log_refused_code(response: httpx.Response) -> None:
    """Say why Entra did not exchange the sign-in code: an expired client
    secret, for example, is error number 7000222. Only its short error and the
    numbers are logged, because its description can repeat what was sent."""
    try:
        answer = response.json()
        error, numbers = answer.get("error"), answer.get("error_codes")
    except (ValueError, AttributeError):
        error = numbers = None
    if not isinstance(error, str) or not re.fullmatch(r"[A-Za-z_]{1,60}", error):
        error = None
    numbers = [n for n in numbers if isinstance(n, int)] if isinstance(numbers, list) else []
    logger.warning(
        "sso_code_refused provider=azure status=%s error=%s error_codes=%s",
        response.status_code, error, ",".join(map(str, numbers)) or None,
    )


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


def _map_group_to_role(group_name: str) -> UserRole:
    """Map group name to UserRole enum."""
    mapping = {
        "students": UserRole.STUDENT,
        "faculty": UserRole.FACULTY,
        "staff": UserRole.STAFF,
        "admin": UserRole.ADMIN,
    }
    return mapping.get(group_name, UserRole.STUDENT)


def _role_for(decision: Decision, assignment: Assignment, own_group: str) -> UserRole:
    """The role that goes with a decision. When MindRouter's own rule decided,
    it follows the job title, even if the job title's group does not exist."""
    own_rule = decision.set_by in (SET_BY_JOB_TITLE, SET_BY_DEFAULT) and assignment.mode != ENTRA
    return _map_group_to_role(own_group if own_rule else decision.group.name)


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
    # Store state in cookie for validation on callback
    response.set_cookie(
        key="azure_oauth_state",
        value=signed_state,
        httponly=True,
        samesite="lax",
        secure=settings.session_cookie_secure,
        max_age=600,  # 10 minutes
    )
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

    # Read who decides about groups now and give the connection back: the
    # calls below wait for Microsoft, and inference uses the same pool.
    assignment = await group_assignment.load(db)
    await db.commit()

    async with httpx.AsyncClient() as client:
        token_response = await client.post(token_url, data=token_data)
        if token_response.status_code != 200:
            _log_refused_code(token_response)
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

        # Not asked when the registration is open to other organisations: one
        # of their administrators could hand out an app role of ours. The
        # answer is then unknown, which moves nobody.
        lookup_problem = None
        ask_entra = assignment.asks_entra and group_assignment.current_entra_problem() is None
        if ask_entra:
            profile["directoryMatches"], profile["directoryRefused"], lookup_problem = await _fitting_rules(
                client, access_token, tokens.get("id_token"), assignment
            )
            profile["directoryAsked"] = [r.key for r in assignment.rules]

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
    if ask_entra:
        await group_assignment.note_lookup(lookup_problem)

    # Set signed session cookie and redirect to dashboard (or agreement)
    from backend.app.dashboard.routes import set_session_cookie, _needs_agreement

    target = "/dashboard/agreement" if await _needs_agreement(db, user) else "/dashboard"
    response = RedirectResponse(url=target, status_code=302)
    set_session_cookie(response, user.id)
    # Clear the OAuth state cookie
    response.delete_cookie(key="azure_oauth_state")
    return response


async def find_or_create_azure_user(db: AsyncSession, profile: dict, direct: bool = True):
    """Find or create a user from Azure AD profile (JIT provisioning).

    Profile fields from Microsoft Graph /me:
    - id: Azure AD object ID (OID)
    - displayName: Full name
    - mail: Email address
    - userPrincipalName: UPN (fallback for email)
    - jobTitle: Job title (used to map to group)
    - department: Department name
    - officeLocation: Office/college location

    Three more are added by the callback, when Entra was asked about groups:
    - directoryMatches: keys of the group rules that fit this person
      (core/group_assignment.py), or None when Entra's answer is unknown
    - directoryRefused: keys of the rules whose group id Entra refuses
    - directoryAsked: keys of all rules there were when Entra was asked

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

    # Who decides about the group. A registered app creating or refreshing an
    # account is not the person signing in: Entra is not asked, and a new
    # account gets its group as if Entra had not answered.
    assignment = await group_assignment.load(db)
    matches = profile.get("directoryMatches") if direct and assignment.asks_entra else None
    asked = profile.get("directoryAsked")
    if asked is not None and not {r.key for r in assignment.rules} <= set(asked):
        matches = None  # a rule was added while Entra was being asked
    own_group = _map_job_title_to_group(job_title)
    own_group_by = SET_BY_DEFAULT if own_group == get_settings().azure_ad_default_group else SET_BY_JOB_TITLE

    if user:
        # Lock the row and read it again: an administrator may have chosen a
        # group while Entra was being asked, and that choice must be seen.
        if direct:
            await group_assignment.lock(db, user)
            matches = group_assignment.with_refused(user, matches, profile.get("directoryRefused") or ())

        # Update existing user with latest Azure AD info
        if not user.azure_oid:
            user.azure_oid = azure_oid
        if display_name:
            user.full_name = display_name
        if department:
            user.department = department
        if college:
            user.college = college

        # The group. Who decides it is set under Admin > Groups, and
        # core/group_assignment.py holds the rules; nobody is ever moved out
        # of an administrator or auditor group.
        #
        # While MindRouter decides (the default), only one kind of account can
        # move here: one a registered app created. It was made from an
        # id_token, which carries no jobTitle, so it is marked unclassified,
        # and this sign-in is the first point where Graph data is available.
        unclassified = not getattr(user, "group_classified", True)
        decision = Decision(reason="not_signing_in")
        if direct:
            decision = await group_assignment.decide_for(
                db, assignment, user, matches,
                own_group=own_group, own_group_by=own_group_by,
                may_settle=unclassified and bool(job_title),
            )
        await group_assignment.apply(db, user, decision)
        if decision.group is not None:
            user.role = _role_for(decision, assignment, own_group)
        if unclassified and decision.reason == "privileged":
            user.group_classified = True  # placed deliberately; apply() settles the others
        if direct:
            group_assignment.remember_answer(user, matches)

        user.last_login_at = datetime.now(timezone.utc)
        if direct:
            user.last_direct_login_at = user.last_login_at
        await db.flush()
        if direct:
            await db.refresh(user, ["group"])  # the one they are in now
        return user

    # 3. Create new user via JIT provisioning
    decision = await group_assignment.decide_for(
        db, assignment, None, matches, own_group=own_group, own_group_by=own_group_by
    )
    group = decision.group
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

    role = _role_for(decision, assignment, own_group)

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
    group_assignment.mark(user, group.id, decision.set_by)
    user.last_login_at = datetime.now(timezone.utc)
    if direct:
        user.last_direct_login_at = user.last_login_at
        group_assignment.remember_answer(user, matches)
    await db.flush()

    await crud.create_quota(db=db, user_id=user.id)

    return user
