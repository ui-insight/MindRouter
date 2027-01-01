############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# first_admin.py: create the first admin account of a new install
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Create the first admin account and its API key.

A fresh database has no users, and nothing else can create the first admin:
SSO provisions non-admin accounts, and the admin API needs an admin key.
This replaces ``scripts/seed_dev_data.py`` for production: the password is
asked for (or read from stdin), never defaulted, and the only thing written
to stdout is the new API key, so a script can capture it::

    printf '%s\\n' "$ADMIN_PASSWORD" | docker compose -f docker-compose.prod.yml \\
        run --rm -T app python -m backend.app.bootstrap admin > admin_api_key

It creates only the *first* admin: when any admin account exists it changes
nothing and says so (exit code 3). Further admins are added in the dashboard.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 1024


class AdminExists(Exception):
    """An admin, or an account with the requested name or email, exists."""


class BootstrapError(Exception):
    """The admin could not be created; the message says why."""


@dataclass(frozen=True)
class CreatedAdmin:
    user_id: int
    username: str
    group: str
    api_key: str
    key_prefix: str


def validate_new_admin(username: str, email: str, password: str) -> None:
    """Raise ValueError with a plain message when an input is unusable."""
    if not username or any(ch.isspace() for ch in username) or len(username) > 100:
        raise ValueError("the username must be 1 to 100 characters with no spaces")
    if "@" not in email or any(ch.isspace() for ch in email) or len(email) > 255:
        raise ValueError("the email address is not valid")
    if not password or not password.strip():
        raise ValueError("the password is empty")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"the password must be at least {MIN_PASSWORD_LENGTH} characters")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise ValueError(f"the password must be at most {MAX_PASSWORD_LENGTH} characters")


async def _admin_group(db):
    from sqlalchemy import select

    from backend.app.db.models import Group

    groups = (
        await db.execute(select(Group).where(Group.is_admin.is_(True)).order_by(Group.id))
    ).scalars().all()
    for group in groups:
        if group.name == "admin":
            return group
    return groups[0] if groups else None


async def _count_admins(db) -> int:
    from sqlalchemy import func, select

    from backend.app.db.models import Group, User

    return (
        await db.execute(
            select(func.count(User.id)).join(Group, User.group_id == Group.id).where(Group.is_admin.is_(True))
        )
    ).scalar_one()


async def create_first_admin(
    db,
    *,
    username: str,
    email: str,
    password: str,
    full_name: str = "Administrator",
    key_name: str = "Bootstrap key",
) -> CreatedAdmin:
    """Create the admin, its quota and an API key in ``db`` (not committed)."""
    from backend.app.db import crud
    from backend.app.db.models import UserRole
    from backend.app.security import generate_api_key, hash_password
    from backend.app.services import group_assignment

    admins = await _count_admins(db)
    if admins:
        raise AdminExists(
            f"{admins} admin account{'s' if admins != 1 else ''} already exist{'s' if admins == 1 else ''}; "
            "nothing was changed. Add further admins under Admin > Users."
        )
    if await crud.get_user_by_username(db, username):
        raise AdminExists(f"a user named {username!r} already exists; nothing was changed.")
    if await crud.get_user_by_email(db, email):
        raise AdminExists(f"an account with the email {email!r} already exists; nothing was changed.")

    group = await _admin_group(db)
    if group is None:
        raise BootstrapError("no admin group exists. Run `alembic upgrade head`, which creates it.")

    user = await crud.create_user(
        db,
        username=username,
        email=email,
        password_hash=hash_password(password),
        role=UserRole.ADMIN,
        full_name=full_name,
        group_id=group.id,
    )
    # A MindRouter account, not one that exists only through an app (migration 088).
    user.last_direct_login_at = datetime.now(UTC)
    group_assignment.choose(user, group.id)
    await crud.create_quota(db, user_id=user.id)

    full_key, key_hash, key_prefix, key_sha256 = generate_api_key()
    await crud.create_api_key(
        db,
        user_id=user.id,
        key_hash=key_hash,
        key_prefix=key_prefix,
        name=key_name,
        key_sha256=key_sha256,
    )
    await crud.log_admin_action(
        db,
        user_id=user.id,
        action="user.create",
        entity_type="user",
        entity_id=str(user.id),
        after_value={
            "username": username,
            "email": email,
            "group_id": group.id,
            "account_type": "local",
            "created_by": "bootstrap",
        },
        detail="first admin, created with python -m backend.app.bootstrap admin",
    )
    return CreatedAdmin(
        user_id=user.id, username=username, group=group.name, api_key=full_key, key_prefix=key_prefix
    )
