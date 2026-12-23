############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# forwarded_user.py: Attribute an inference request to the
#     end user a trusted service named, creating a "ghost"
#     account on first sight.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Per-user attribution of requests from a promoted service key.

A trusted first-party app (openwebui among them) holds a MindRouter API key
that has been PROMOTED to service status (``api_keys.is_service``, set only
when an admin approves a service-key request — migration 045). Such an app
can name the end user behind each request with a header carrying the user's
email (openwebui's ``{{USER_EMAIL}}`` custom-header placeholder), and
MindRouter attributes the request to that user:

  * an existing account whose email matches is used as-is;
  * otherwise a GHOST account is created on first sight — default group,
    ``group_classified = False``, no password, no SSO identity, and
    ``last_direct_login_at`` left NULL. It cannot log in anywhere; it exists
    only to attribute the app's traffic. The user's first direct MindRouter
    sign-in adopts it by email (the existing SSO linking rule) and settles
    its group from the directory.

WHY THE SERVICE-KEY GATE: naming a user is an impersonation primitive —
whoever holds the credential decides whose quota, telemetry, and fair share
the traffic lands on. A plain (non-service) key must NOT be able to do it:
its owner is a person, and letting a person mint or attribute accounts under
someone else's email is exactly the takeover the SSO linking rules exist to
prevent. Promotion is the operator's deliberate, audited decision that this
app may act on behalf of its users, so only a promoted key may.

THE ONE CONTROL ON TOP OF THE GATE — the ghost toggle
(``api_keys.allow_ghost_creation``, default off) is the whole attribution
switch for a service key:

  * toggle ON  — forwarded-user attribution is ENABLED: the bare email header
    is read and the request is attributed to that user (existing account, or
    a ghost minted for an unseen email).
  * toggle OFF — the email header is IGNORED entirely: the request is
    attributed to the key's owner, as if no forwarded identity were present.

The email header itself is NOT authenticated — it rides in a plain header the
key holder can set to any address. That is the accepted trade for the
trusted-app path: the service-key promotion IS the trust decision (the
operator audited and approved this app to act for its users), and the toggle
controls the blast radius — with it off, a key can only attribute to emails
that already have accounts, never mint new ones. A signed-identity header
(HMAC over the email with a per-key assertion secret) existed for a stricter
model but was removed: for a trusted first-party app on a private network the
promotion gate plus the toggle is the control, and the static per-key secret
it required was operational overhead with no proportional benefit. If a
deployment ever needs cryptographic proof of the key holder, that is the
point to reintroduce it — not before.

TWO FURTHER CONTROLS ON TOP OF THE GATE — per-key allowlists
(migration 097), set by the admin at approval time. Both are
MANDATORY while the toggle is on: a key with either list unset is
refused 403 at request time and refused at approval time, because
attribution is impersonation and an unset list would make the header
honest from any address for any domain. The helpers below still
return True for an empty list — that is the pure-function contract —
but auth.py never calls them with an empty list: it checks
presence first and fails closed.

  * ``api_keys.forwarded_allowed_ips`` — CIDR ranges the email header
    may be honoured from. A request from outside the list is refused
    403, so a leaked service key alone is not enough to name an
    account: the caller must also be on the app's address(es).
  * ``api_keys.forwarded_allowed_domains`` — email domain suffixes.
    A suffix matches the domain and every subdomain, so
    ``montana.edu`` covers ``student.montana.edu`` and
    ``msu.montana.edu``. A forwarded email outside the list is refused
    403, so the key cannot attribute to (or mint ghosts for) accounts
    outside the institution.

With the toggle off the header is ignored, so the allowlists are
meaningless and may stay unset.
"""

import ipaddress
from typing import Iterable, Optional, Tuple

from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

# Header the end user's email arrives in. openwebui's custom-header
# placeholder {{USER_EMAIL}} fills this; the name is configurable so a
# different app can use its own convention.
FORWARDED_USER_EMAIL_HEADER = "X-OpenWebUI-User-Email"


def get_forwarded_email(headers, header_name: str = FORWARDED_USER_EMAIL_HEADER) -> Optional[str]:
    """Read the end user's email from the request headers, or None.

    Returns the lowercased, trimmed email when the header is present and
    looks like an address; None when absent or malformed (a malformed header
    is treated as "no forwarded identity", not as an error — the request
    falls back to the key's owner).
    """
    raw = headers.get(header_name)
    if not raw:
        return None
    email = raw.strip().lower()
    if not email or "@" not in email or len(email) > 255:
        return None
    return email


def parse_csv(value: Optional[str]) -> Tuple[str, ...]:
    """Split a comma-separated allowlist value, normalizing each entry.

    Returns an empty tuple for NULL/empty — the callers treat that as
    "no restriction". Entries are lowercased, trimmed, and empties are
    dropped, so an admin's ``"  Montana.EDU , student.montana.edu "``
    parses the same as the clean form.
    """
    if not value:
        return ()
    return tuple(
        entry.strip().lower() for entry in value.split(",") if entry.strip()
    )


def email_domain_allowed(email: str, allowed_domains: Iterable[str]) -> bool:
    """True when ``email``'s domain is inside the allowlist.

    A suffix matches the domain itself and every subdomain:
    ``montana.edu`` allows ``a@montana.edu``, ``a@student.montana.edu``
    and ``a@msu.montana.edu``, but not ``a@notmontana.edu`` (the suffix
    must sit on a dot boundary). An empty allowlist allows everything
    at this level; auth.py requires a non-empty list before calling.
    """
    domains = tuple(suffix.strip().lower() for suffix in allowed_domains)
    if not domains:
        return True
    domain = email.rsplit("@", 1)[-1].lower()
    if not domain:
        return False
    return any(domain == suffix or domain.endswith("." + suffix) for suffix in domains)


def ip_in_allowlist(ip: Optional[str], allowed_cidrs: Iterable[str]) -> bool:
    """True when ``ip`` falls inside one of the CIDR allowlist entries.

    An empty allowlist allows every address at this level; auth.py
    requires a non-empty list before calling. Bare
    addresses are accepted as host routes (``/32`` or ``/128``). An
    unparseable entry is skipped rather than failing open or closed —
    a typo in one range must not silently disable the whole list, and
    the admin who saved it can see the value in the dashboard. An
    unparseable ``ip`` (including None) never matches a non-empty list.
    """
    cidrs = tuple(allowed_cidrs)
    if not cidrs:
        return True
    if not ip:
        return False
    try:
        addr = ipaddress.ip_address(ip.strip())
    except ValueError:
        return False
    for entry in cidrs:
        try:
            network = ipaddress.ip_network(entry.strip(), strict=False)
        except ValueError:
            continue
        if addr.version == network.version and addr in network:
            return True
    return False


async def resolve_forwarded_user(
    db,
    email: str,
    allow_ghost: bool = False,
) -> Tuple[object, bool]:
    """Resolve the MindRouter account for a forwarded-user email.

    Returns ``(user, created)``. An existing account (matched by email) is
    returned with ``created=False``. Otherwise, when ``allow_ghost`` is True,
    a ghost account is created: default group, unclassified, no password, no
    SSO identity, and ``last_direct_login_at`` left NULL so it does not count
    as a direct MindRouter user until the person actually signs in.

    When ``allow_ghost`` is False (the default — the toggle is off), an unseen
    email is NOT created: ``resolve_forwarded_user`` returns ``(None, False)``
    and the caller refuses the request. Ghost creation is the stronger
    privilege and is opt-in per service key.

    A ghost is NOT an Entra identity yet — it has no ``azure_oid`` — so it is
    created directly rather than through the Azure driver, which requires an
    oid and would refuse a None. The account-linking rule still applies: an
    email match only ever adopts an account no identity provider has claimed,
    and a ghost whose email later collides with a claimed account is refused
    by that rule on the person's first direct sign-in rather than overriding
    it.
    """
    from backend.app.db import crud

    email = email.strip().lower()

    existing = await crud.get_user_by_email(db, email)
    if existing is not None:
        # An account already exists for this email. Use it as-is — do NOT
        # touch its group, identity, or classification. If it is already an
        # Entra/SSO account, the forwarded email simply attributes traffic to
        # the real account; if it is an unclaimed local account, the person's
        # first direct sign-in will adopt it through the normal linking rule.
        return existing, False

    if not allow_ghost:
        # Toggle off: an unseen email is refused, not minted. The caller
        # reports this as an auth failure (the email names no account here).
        logger.info("forwarded_user_unseen_email_refused email=%s", email)
        return None, False

    # users.email and users.username are both UNIQUE, and ghost creation is a
    # read-then-insert with no lock. Two simultaneous first-queries from the
    # same new user (two browser tabs, or two workers) can both decide the
    # account does not exist. Whoever loses the insert race rolls back and
    # retries — by then the winner's row is committed and the lookup finds it.
    from sqlalchemy.exc import IntegrityError

    try:
        return await _create_ghost_user(db, email)
    except IntegrityError:
        await db.rollback()
        logger.info("forwarded_user_ghost_raced email=%s", email)
        existing = await crud.get_user_by_email(db, email)
        if existing is not None:
            return existing, False
        # Still nothing: the winner's row was not visible yet. One more
        # attempt rather than fail the request.
        return await _create_ghost_user(db, email)


async def _create_ghost_user(db, email: str) -> Tuple[object, bool]:
    """Create the ghost account for ``email``. Raises IntegrityError on a race."""
    from backend.app.db import crud

    settings = get_settings()
    group = await crud.get_group_by_name(db, settings.azure_ad_default_group)
    if group is None:
        # users.group_id is NOT NULL (migration 009): provisioning without a
        # group would raise IntegrityError and surface as a bare 500. Refuse
        # cleanly — the caller reports an auth failure, not a server fault.
        logger.error(
            "forwarded_user_default_group_missing group=%s "
            "(create the group or fix AZURE_AD_DEFAULT_GROUP)",
            settings.azure_ad_default_group,
        )
        return None, False

    # Username from the email prefix, de-duplicated the same way the Azure
    # driver does it (users.username is UNIQUE).
    username = email.split("@")[0]
    if await crud.get_user_by_username(db, username):
        username = f"{username}_{email.split('@')[0][:8]}{abs(hash(email)) % 10000}"

    user = await crud.create_user(
        db=db,
        username=username,
        email=email,
        password_hash=None,
        role=_role_for_group(group.name),
        full_name=None,
        group_id=group.id,
    )
    # Populate the group relationship in memory. create_user sets group_id but
    # leaves the relationship unloaded, and the inference path reads user.group
    # (effective_token_budget) outside an async context — a lazy load there
    # raises MissingGreenlet. Assigning the already-fetched group populates it
    # with zero extra IO, so getattr(user, "group") returns the cached object.
    user.group = group
    # A ghost has no Entra oid, no SSO identity, and no password. It is marked
    # unclassified so the person's first direct MindRouter sign-in settles its
    # group from the directory (jobTitle / app roles), exactly like an
    # app-provisioned account. last_direct_login_at stays NULL: this is not a
    # sign-in to MindRouter, so the account must not count as a direct user
    # until the person actually signs in (migration 088's audience rule).
    user.group_classified = False
    await db.flush()

    # Seed the quota row from the group's rpm_limit, as every other provisioning
    # path does — RPM is copied into the quota row at creation, not read from
    # the group at request time.
    await crud.create_quota(db=db, user_id=user.id, rpm_limit=group.rpm_limit)

    logger.info(
        "forwarded_user_ghost_created user_id=%s username=%s email=%s group=%s",
        user.id, username, email, group.name,
    )
    return user, True


def _role_for_group(group_name: str):
    """Map a group name to a UserRole, mirroring azure_auth._map_group_to_role.

    Kept local to avoid importing the dashboard package from security/. The
    ghost lands in the default group, whose name is not one of the four mapped
    names, so this resolves to STUDENT — the same default the Azure driver
    gives an unmapped group.
    """
    from backend.app.db.models import UserRole

    mapping = {
        "students": UserRole.STUDENT,
        "faculty": UserRole.FACULTY,
        "staff": UserRole.STAFF,
        "admin": UserRole.ADMIN,
    }
    return mapping.get(group_name, UserRole.STUDENT)