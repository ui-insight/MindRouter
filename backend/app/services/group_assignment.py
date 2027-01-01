############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# group_assignment.py: store and apply who decides a person's group
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The database side of core/group_assignment.py.

The admin page, the admin API and the install-time command all go through these
functions, so a setting is checked and recorded the same way from each of them.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Collection, Mapping, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core import group_assignment as rules
from backend.app.core.group_assignment import Assignment, Decision
from backend.app.db import crud
from backend.app.db.models import AppConfig, Group, User
from backend.app.logging_config import get_logger
from backend.app.settings import get_settings

logger = get_logger(__name__)

# What became of the last questions to Entra; absent while all is well.
STATUS_KEY = "groups.entra_lookup"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: Optional[datetime]) -> Optional[datetime]:
    return value if value is None or value.tzinfo else value.replace(tzinfo=timezone.utc)


def _parsed(value: Optional[str]) -> Any:
    try:
        return json.loads(value) if value is not None else None
    except ValueError:
        return None


async def groups_by_name(db: AsyncSession) -> dict[str, Group]:
    return {g.name: g for g in await crud.get_all_groups(db)}


def current_entra_problem() -> Optional[str]:
    settings = get_settings()
    return rules.entra_problem(settings.azure_ad_enabled, settings.azure_ad_tenant_id)


# --- the setting ---------------------------------------------------------------------


async def load(db: AsyncSession) -> Assignment:
    """The setting in force. Read at each sign-in and never cached, so all
    workers follow a change at once."""
    return rules.parse_stored(await crud.get_config_json(db, rules.CONFIG_KEY))


STALE = "Somebody else changed this in the meantime. Load it again, then make your change."
# The row changed since this transaction began; lock wait ran out; deadlock.
_CHANGED_MEANWHILE = {1020, 1205, 1213}


async def save(
    db: AsyncSession,
    new: Mapping[str, Any],
    *,
    actor_id: Optional[int],
    ip_address: Optional[str] = None,
) -> Assignment:
    """Check and store a setting; the caller commits.

    ``new`` may leave out what should stay. A ``revision`` in it must be the
    stored one, so that two administrators cannot overwrite each other.
    Raises AssignmentError (StaleRevision for the latter); then the caller
    rolls back.
    """
    try:
        return await _save(db, new, actor_id, ip_address)
    except IntegrityError:  # the very first save, twice at the same moment
        raise rules.StaleRevision(STALE) from None
    except OperationalError as exc:
        if exc.orig is not None and exc.orig.args[:1] and exc.orig.args[0] in _CHANGED_MEANWHILE:
            raise rules.StaleRevision(STALE) from None
        raise


async def _save(db: AsyncSession, new: Mapping[str, Any], actor_id: Optional[int], ip_address: Optional[str]) -> Assignment:
    # Locked, so that two changes at the same moment happen one after another.
    # The value must come from the locking read itself: a plain read afterwards
    # could still see this transaction's older snapshot.
    locked = (await db.execute(
        select(AppConfig).where(AppConfig.key == rules.CONFIG_KEY)
        .with_for_update().execution_options(populate_existing=True)
    )).scalar_one_or_none()
    previous = rules.parse_stored(_parsed(locked.value if locked else None))
    if new.get("revision") is not None and new["revision"] != previous.revision:
        raise rules.StaleRevision(STALE)
    updated = rules.build(
        new, previous, await groups_by_name(db), get_settings().azure_ad_default_group, current_entra_problem()
    )
    await crud.set_config(db, rules.CONFIG_KEY, updated.as_dict(), description=rules.CONFIG_DESCRIPTION)
    await crud.log_admin_action(
        db, user_id=actor_id, action="group_assignment.update", entity_type="config", entity_id=rules.CONFIG_KEY,
        before_value=previous.as_dict(), after_value=updated.as_dict(), ip_address=ip_address,
    )
    return updated


# --- groups that have rules -----------------------------------------------------------


async def check_group_may_go(db: AsyncSession, group: Group) -> None:
    """Refuse to delete a group that rules point to."""
    count = len((await load(db)).rules_for(group.name))
    if count:
        raise rules.AssignmentError(
            f"Cannot delete this group: {count} Entra rule{'s point' if count != 1 else ' points'} to it. "
            "Remove that first."
        )


async def check_group_may_get_rights(db: AsyncSession, group: Group) -> None:
    """Refuse administrator or auditor rights for a group that is filled
    without an administrator choosing each person."""
    assignment = await load(db)
    if assignment.rules_for(group.name):
        raise rules.AssignmentError(
            "Entra rules fill this group. Remove the rules before you give it administrator or auditor rights."
        )
    if assignment.mode == rules.ENTRA and group.name == get_settings().azure_ad_default_group:
        raise rules.AssignmentError(
            "Everybody who fits no Entra rule is put into this group, so it cannot get administrator or auditor rights."
        )


# --- one person ----------------------------------------------------------------------


def mark(user: User, group_id: int, set_by: str) -> None:
    """Put the person into the group and note who decided it."""
    user.group_id = group_id
    user.group_set_by = set_by
    user.group_set_at = _now()
    user.group_classified = True


def choose(user: User, group_id: int) -> None:
    """An administrator chose this group for this person."""
    mark(user, group_id, rules.SET_BY_ADMIN)
    user.pinned_group_id = group_id


async def release(db: AsyncSession, user: User) -> None:
    """Forget the administrator's choice. The person keeps the group until the
    next sign-in decides, except that administrator and auditor rights end now:
    no rule would ever take them away."""
    current = await crud.get_group_by_id(db, user.group_id)
    if current is not None and current.has_admin_read:
        default = await crud.get_group_by_name(db, get_settings().azure_ad_default_group)
        if default is None or default.has_admin_read:
            raise rules.AssignmentError("There is no ordinary default group to move this person to. Choose a group instead.")
        mark(user, default.id, rules.SET_BY_DEFAULT)
    elif user.group_set_by == rules.SET_BY_ADMIN:
        # No longer anyone's choice: a sign-in may decide again.
        user.group_set_by = rules.SET_BY_DEFAULT
    user.pinned_group_id = None


def manual_choice_problem(assignment: Assignment, user: User, group: Group) -> Optional[str]:
    """Why an administrator cannot put this person into this group, or None."""
    if assignment.mode == rules.ENTRA and user.azure_oid and not group.has_admin_read:
        return (
            "Entra decides this person's group. Here you can only make someone an administrator or auditor. "
            "For another group, change the person's groups in Entra, or the rules."
        )
    return None


async def decide_for(
    db: AsyncSession,
    assignment: Assignment,
    user: Optional[User],
    matches: Optional[Collection[str]],
    *,
    own_group: Optional[str] = None,
    own_group_by: str = rules.SET_BY_DEFAULT,
    may_settle: bool = False,
    groups: Optional[Mapping[str, Group]] = None,
    mode: Optional[str] = None,
) -> Decision:
    """:func:`core.group_assignment.decide` with the groups looked up.

    ``user`` None means a new account. ``own_group`` is what MindRouter's own
    rule gives this person; without that group, the default group is used.
    """
    groups = groups if groups is not None else await groups_by_name(db)
    default = groups.get(get_settings().azure_ad_default_group)
    fallback = groups.get(own_group) if own_group else None
    if fallback is None:
        # An existing person is not moved for want of the right group.
        fallback = default if user is None or not may_settle else None
        own_group_by = rules.SET_BY_DEFAULT
    by_id = {g.id: g for g in groups.values()}
    return rules.decide(
        assignment,
        current=None if user is None else by_id.get(user.group_id),
        matches=matches,
        groups=groups,
        default=default,
        fallback=fallback,
        fallback_by=own_group_by,
        pinned=None if user is None else by_id.get(user.pinned_group_id),
        set_by=None if user is None else user.group_set_by,
        unsettled=may_settle,
        mode=mode,
    )


async def apply(db: AsyncSession, user: User, decision: Decision) -> bool:
    """Carry out a decision about an existing person. True if they moved."""
    if decision.group is None:
        return False
    before = {"group_id": user.group_id, "group_set_by": user.group_set_by}
    moved = user.group_id != decision.group.id
    if moved or user.group_set_by != decision.set_by:
        mark(user, decision.group.id, decision.set_by)
    user.group_classified = True
    if moved:
        # The person did not do this and no administrator did either, so the
        # record has no actor. It names the rule, never the person's other
        # groups, roles or job title.
        await crud.log_admin_action(
            db, user_id=None, action="user.group_at_sign_in", entity_type="user", entity_id=str(user.id),
            before_value=before,
            after_value={"group_id": decision.group.id, "group_set_by": decision.set_by},
            detail=f"{decision.reason}: {decision.rule.label or decision.rule.key}" if decision.rule else decision.reason,
        )
        logger.info("user_group_changed_at_sign_in", user_id=user.id, from_group=before["group_id"],
                    to_group=decision.group.id, reason=decision.reason)
    return moved


def remember_answer(user: User, matches: Optional[Collection[str]]) -> None:
    """Keep which rules fitted, for the preview. An unknown answer keeps the last one."""
    if matches is not None:
        user.directory_matches = sorted(matches)
        user.directory_checked_at = _now()


# --- what would a switch do? ----------------------------------------------------------


@dataclass(frozen=True)
class PreviewRow:
    user: User
    now: Optional[Group]
    then: Optional[Group]   # None = not known yet
    reason: str

    @property
    def moves(self) -> bool:
        return self.then is not None and (self.now is None or self.then.id != self.now.id)


def _answer_of(assignment: Assignment, user: User) -> Optional[Collection[str]]:
    """The stored answer, if it covers every rule there is now."""
    checked, newest = _utc(user.directory_checked_at), assignment.newest_rule_at
    if checked is None or user.directory_matches is None or (newest is not None and checked < newest):
        return None
    return user.directory_matches


async def preview(db: AsyncSession, assignment: Assignment) -> dict[str, list[PreviewRow]]:
    """For each mode, where everybody who signs in with Entra would end up at
    their next sign-in, as far as Entra's stored answers say."""
    groups = await groups_by_name(db)
    by_id = {g.id: g for g in groups.values()}
    people = (
        await db.execute(
            select(User).where(User.azure_oid.is_not(None), User.deleted_at.is_(None)).order_by(User.username)
        )
    ).scalars().all()
    result: dict[str, list[PreviewRow]] = {}
    for mode in rules.MODES:
        rows = []
        for user in people:
            now = by_id.get(user.group_id)
            decision = await decide_for(db, assignment, user, _answer_of(assignment, user), groups=groups, mode=mode)
            then = None if decision.reason == "unknown" else decision.group or now
            rows.append(PreviewRow(user, now, then, decision.reason))
        result[mode] = rows
    return result


def preview_counts(rows: list[PreviewRow]) -> dict[str, int]:
    unknown = sum(r.then is None for r in rows)
    move = sum(r.moves for r in rows)
    return {"stay": len(rows) - unknown - move, "move": move, "unknown": unknown}


async def people_per_rule(db: AsyncSession) -> Counter:
    """How many people fitted each rule when Entra was last asked about them."""
    stored = await db.execute(
        select(User.directory_matches).where(User.directory_checked_at.is_not(None), User.deleted_at.is_(None))
    )
    return Counter(key for (keys,) in stored for key in keys or ())


# --- is Entra answering? --------------------------------------------------------------


async def lookup_status(db: AsyncSession) -> Optional[dict]:
    status = await crud.get_config_json(db, STATUS_KEY)
    return status if isinstance(status, dict) and status.get("reason") else None


async def note_lookup(reason: Optional[str]) -> None:
    """Record that Entra did not answer (``reason``) or answered again (None).

    In a session of its own, after the sign-in is committed, and never raises:
    this note must not be able to break a sign-in.
    """
    from backend.app.db.session import get_async_db_context

    try:
        async with get_async_db_context() as db:
            status = await lookup_status(db)
            if reason is None:
                if status is not None:
                    await crud.set_config(db, STATUS_KEY, None)
            else:
                await crud.set_config(
                    db, STATUS_KEY,
                    {"reason": reason, "count": int((status or {}).get("count") or 0) + 1,
                     "since": (status or {}).get("since") or _now().isoformat(), "last": _now().isoformat()},
                    description="Why Entra last did not answer about groups (written at sign-in)",
                )
            await db.commit()
    except Exception as exc:
        logger.warning("group_lookup_note_failed", error=type(exc).__name__)
