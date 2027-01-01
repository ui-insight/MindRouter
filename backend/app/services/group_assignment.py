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

from sqlalchemy import func, select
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
MAX_STORED = 60_000  # app_config.value is a TEXT column of 65,535 bytes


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


def default_group(groups: Mapping[str, Group]) -> Optional[Group]:
    """The group of Entra accounts for which nothing else decides."""
    return rules.named(groups, get_settings().azure_ad_default_group)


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
    detail: Optional[str] = None,
) -> Assignment:
    """Check and store a setting; the caller commits.

    ``new`` may leave out what should stay. A ``revision`` in it must be the
    stored one, so that two administrators cannot overwrite each other.
    ``detail`` is a note for the audit log, for a change without an actor.
    Raises AssignmentError (StaleRevision for the latter); then the caller
    rolls back.
    """
    try:
        return await _save(db, new, actor_id, ip_address, detail)
    except IntegrityError:  # the very first save, twice at the same moment
        raise rules.StaleRevision(STALE) from None
    except OperationalError as exc:
        if exc.orig is not None and exc.orig.args[:1] and exc.orig.args[0] in _CHANGED_MEANWHILE:
            raise rules.StaleRevision(STALE) from None
        raise


async def _save(
    db: AsyncSession, new: Mapping[str, Any], actor_id: Optional[int], ip_address: Optional[str], detail: Optional[str]
) -> Assignment:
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
    if len(json.dumps(updated.as_dict())) > MAX_STORED:
        raise rules.AssignmentError("The rules are too long to be stored. Use shorter names.")
    await crud.set_config(db, rules.CONFIG_KEY, updated.as_dict(), description=rules.CONFIG_DESCRIPTION)
    if await lookup_status(db) is not None:
        # It may be about a rule that is gone, or Entra is not asked any more.
        # If the trouble is still there, the next sign-in notes it again.
        await crud.set_config(db, STATUS_KEY, None)
    await crud.log_admin_action(
        db, user_id=actor_id, action="group_assignment.update", entity_type="config", entity_id=rules.CONFIG_KEY,
        before_value=previous.as_dict(), after_value=updated.as_dict(), ip_address=ip_address, detail=detail,
    )
    return updated


# --- groups that have rules -----------------------------------------------------------


async def check_group_may_go(db: AsyncSession, group: Group) -> None:
    """Refuse to delete a group that rules, or everybody without a fitting
    rule, would be put into."""
    assignment = await load(db)
    default = default_group(await groups_by_name(db)) if assignment.mode == rules.ENTRA else None
    if default is not None and default.id == group.id:
        raise rules.AssignmentError("Cannot delete this group: everybody who fits no Entra rule is put into it.")
    count = len(assignment.rules_for(group.name))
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
            "Entra rules fill this group, so it cannot get administrator or auditor rights. Use another group for that."
        )
    placed = (await db.execute(
        select(func.count(User.id)).where(
            User.group_id == group.id, User.group_set_by == rules.SET_BY_RULE, User.deleted_at.is_(None),
            User.pinned_group_id.is_distinct_from(group.id))  # unless an administrator chose it, too
    )).scalar_one()
    if placed:
        raise rules.AssignmentError(
            f"An Entra rule put {placed} {'person' if placed == 1 else 'people'} into this group, who would all get "
            "these rights and keep them. Use another group for administrators and auditors."
        )
    default = default_group(await groups_by_name(db)) if assignment.mode == rules.ENTRA else None
    if default is not None and default.id == group.id:
        raise rules.AssignmentError(
            "Everybody who fits no Entra rule is put into this group, so it cannot get administrator or auditor rights."
        )


# --- one person ----------------------------------------------------------------------


async def lock(db: AsyncSession, user: User) -> None:
    """Lock the person's row and read it again, before the group is decided or
    chosen. Otherwise a sign-in and an administrator at the same moment could
    each write half of it. Call it before anything is changed: the commit ends
    the transaction that looked the person up, since newer MariaDB refuses to
    lock a row that changed after the transaction began (error 1020)."""
    await db.commit()
    await db.refresh(user, with_for_update=True)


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
        default = default_group(await groups_by_name(db))
        if default is None or default.has_admin_read:
            raise rules.AssignmentError("There is no ordinary default group to move this person to. Choose a group instead.")
        mark(user, default.id, rules.SET_BY_DEFAULT)
    elif user.group_set_by == rules.SET_BY_ADMIN:
        # No longer anyone's choice: a sign-in may decide again.
        user.group_set_by = rules.SET_BY_DEFAULT
    user.pinned_group_id = None


def mode_for(assignment: Assignment, user: User) -> str:
    """Who decides about this person at present. People who do not sign in
    with Entra are not under the rules. And while Entra cannot be asked (its
    settings were removed, say), somebody must still be able to move people."""
    if not user.azure_oid or (assignment.mode == rules.ENTRA and current_entra_problem()):
        return rules.MINDROUTER
    return assignment.mode


def manual_choice_problem(assignment: Assignment, user: User, group: Group) -> Optional[str]:
    """Why an administrator cannot put this person into this group, or None."""
    if mode_for(assignment, user) == rules.ENTRA and not group.has_admin_read:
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
    default = default_group(groups)
    fallback = rules.named(groups, own_group)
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


def with_refused(user: User, matches: Optional[Collection[str]], refused: Collection[str]) -> Optional[set[str]]:
    """The rules that fit, when Entra refused the group id of some of them.

    Such a rule (a typing mistake, a deleted group) counts for this person as
    it did the last time. So nobody loses a group because of it, nobody new
    gets one, and the other rules go on working.
    """
    return None if matches is None else {*matches, *(set(refused) & set(user.directory_matches or ()))}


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
    reason: str             # "own_rule": by the job title, which is not stored; `then` is the default group
    answered: bool = False  # Entra was asked about this person and every rule there is now

    @property
    def moves(self) -> bool:
        return self.then is not None and (self.now is None or self.then.id != self.now.id)


def changed_since(user: User, group_set_at: Optional[datetime]) -> bool:
    """Was the person's group decided anew after a client read it?"""
    return _utc(user.group_set_at) != _utc(group_set_at)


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
            answer = _answer_of(assignment, user)
            decision = await decide_for(db, assignment, user, answer, groups=groups, mode=mode)
            reason = decision.reason
            if reason == "keep" and not user.group_classified and answer is None:
                # An app created the account. The job title decides at the
                # first sign-in here, and it is not stored.
                reason = "unknown"
            then = None if reason == "unknown" else decision.group or now
            rows.append(PreviewRow(user, now, then, reason, answer is not None))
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
