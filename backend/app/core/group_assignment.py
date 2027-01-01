############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# group_assignment.py: the one place that decides which group a
#     person who signs in with Microsoft Entra belongs to
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Who decides a person's group: MindRouter, Entra, or both?

MindRouter's groups hold the limits and rights whatever the answer is. Entra
groups and Entra app roles are only lists of people. Ordered **rules** map them
to MindRouter groups, and the first rule that fits a person decides.

``decided_by`` has three values:

``mindrouter`` (the default)
    Entra is never asked. An administrator chooses the group; a new account
    gets one from its job title, or the default group.
``both``
    Someone who fits a rule gets that rule's group at every sign-in. A group an
    administrator chose for a person wins over the rules. Without a fitting
    rule everything is as under ``mindrouter``.
``entra``
    Someone who fits a rule gets that rule's group at every sign-in, everybody
    else the default group. Groups chosen by an administrator do not count, but
    they are remembered and count again after a switch back.

Four things hold in every mode:

* A rule never leads into a group with administrator or auditor rights, and
  nobody is ever moved out of one. That is checked here at the decision too,
  because a group can get those rights after the rule was saved.
* An answer that could not be read is *unknown*, never "fits no rule": it
  changes nothing and never blocks a sign-in.
* Without rules Entra is not asked, whatever ``decided_by`` says, so an empty
  list cannot send everybody to the default group.
* Rules name a group by its slug, which cannot be changed, not by its id: a
  restored backup matches groups by name and may give them other ids.

``trial`` asks Entra at each sign-in and stores the answer without moving
anybody, so that the admin page can show what a switch would do.

This module knows nothing about Microsoft Graph or HTTP. The sign-in driver
hands it the keys of the fitting rules (dashboard/azure_auth.py).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Collection, Mapping, Optional, Sequence

from backend.app.logging_config import get_logger

logger = get_logger(__name__)

CONFIG_KEY = "groups.assignment"
CONFIG_DESCRIPTION = "Who decides a person's group (MindRouter, Entra or both) and the rules for it"

MINDROUTER, BOTH, ENTRA = "mindrouter", "both", "entra"
MODES = (MINDROUTER, BOTH, ENTRA)

KIND_GROUP, KIND_ROLE = "group", "role"
KINDS = (KIND_GROUP, KIND_ROLE)

# Microsoft Graph answers for at most 20 groups per request. One request means
# no half-answered question.
MAX_GROUP_RULES = 20
MAX_RULES = 100

# users.group_set_by. NULL = not recorded (from before this existed).
SET_BY_ADMIN, SET_BY_RULE, SET_BY_JOB_TITLE, SET_BY_DEFAULT = "admin", "rule", "job_title", "default"

# Tenant names that let people of other organisations sign in. Their
# administrators could hand out an app role with a matching name.
SHARED_TENANTS = frozenset({"common", "organizations", "consumers"})


class AssignmentError(ValueError):
    """The setting cannot be saved; the message is meant for the administrator."""


class StaleRevision(AssignmentError):
    """Somebody else saved the setting in the meantime."""


@dataclass(frozen=True)
class Rule:
    kind: str
    value: str        # object id of an Entra group (lower case), or an app role's value
    group: str        # slug of the MindRouter group
    label: str = ""   # a note for administrators; never looked up or checked
    added_at: str = ""  # ISO time; people asked about before it are "not known yet"

    @property
    def key(self) -> str:
        """What makes a rule the same rule; also stored per person."""
        return f"{self.kind}:{self.value}"

    def as_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "value": self.value, "group": self.group,
                "label": self.label, "added_at": self.added_at}


@dataclass(frozen=True)
class Assignment:
    decided_by: str = MINDROUTER
    trial: bool = False
    revision: int = 0
    rules: tuple[Rule, ...] = field(default_factory=tuple)

    @property
    def mode(self) -> str:
        """The mode in force: without rules there is nothing for Entra to decide."""
        return self.decided_by if self.rules else MINDROUTER

    @property
    def asks_entra(self) -> bool:
        return bool(self.rules) and (self.decided_by != MINDROUTER or self.trial)

    @property
    def newest_rule_at(self) -> Optional[datetime]:
        times = [t for t in (_parse_time(r.added_at) for r in self.rules) if t]
        return max(times) if times else None

    def rules_for(self, group: str) -> list[Rule]:
        return [r for r in self.rules if r.group == group]

    def as_dict(self) -> dict[str, Any]:
        return {"decided_by": self.decided_by, "trial": self.trial, "revision": self.revision,
                "rules": [r.as_dict() for r in self.rules]}


def _parse_time(value: Any) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def named(groups: Mapping[str, Any], name: Optional[str]) -> Any:
    """The group with this slug, found as MariaDB finds it: without regard to
    upper and lower case or spaces at the end. Settings such as
    AZURE_AD_DEFAULT_GROUP are written by hand."""
    if not name:
        return None
    wanted = name.rstrip().casefold()
    return groups.get(name) or next((g for n, g in groups.items() if n.rstrip().casefold() == wanted), None)


# --- reading and checking the setting ------------------------------------------------


def parse_stored(raw: Any) -> Assignment:
    """The stored setting. Anything unreadable means ``mindrouter``: a damaged
    value must not move people."""
    if raw is None:
        return Assignment()
    try:
        rules = tuple(
            Rule(kind=r["kind"], value=r["value"], group=r["group"],
                 label=r.get("label") or "", added_at=r.get("added_at") or "")
            for r in raw.get("rules", [])
        )
        if raw["decided_by"] not in MODES or any(
            r.kind not in KINDS or not all(isinstance(v, str) for v in (r.value, r.group, r.label)) for r in rules
        ):
            raise ValueError("unknown value")
        return Assignment(decided_by=raw["decided_by"], trial=raw.get("trial") is True,
                          revision=int(raw.get("revision") or 0), rules=rules)
    except (KeyError, TypeError, ValueError, AttributeError):
        logger.error("group_assignment_unreadable", note="treated as decided_by=mindrouter; save it again under Admin > Groups")
        return Assignment()


def _clean_rule(raw: Mapping[str, Any], number: int, groups: Mapping[str, Any], trusted: Collection[tuple]) -> Rule:
    def text(name: str) -> str:
        value = raw.get(name)
        if value is not None and not isinstance(value, str):
            raise AssignmentError(f"Rule {number}: {name} must be text.")
        return (value or "").strip()

    kind, value, group, label = text("kind"), text("value"), text("group"), text("label")
    if kind not in KINDS:
        raise AssignmentError(f"Rule {number}: the kind must be 'group' (an Entra group) or 'role' (an app role).")
    if kind == KIND_GROUP:
        try:
            value = str(uuid.UUID(value))
        except ValueError:
            raise AssignmentError(
                f"Rule {number}: this is not an object ID. It looks like "
                "1a2b3c4d-0000-0000-0000-000000000000. Did you paste the group's name?"
            ) from None
    elif not value or len(value) > 120 or any(c.isspace() for c in value):
        raise AssignmentError(
            f"Rule {number}: enter the app role's value, as it is in the app registration (up to 120 characters, no spaces)."
        )
    if len(label) > 100:
        raise AssignmentError(f"Rule {number}: the name can have up to 100 characters.")
    if (kind, value, group) in trusted:
        return Rule(kind=kind, value=value, group=group, label=label)
    target = named(groups, group)
    if target is None:
        raise AssignmentError(f"Rule {number}: there is no MindRouter group '{group[:50]}'.")
    if target.has_admin_read:
        raise AssignmentError(
            f"Rule {number}: a rule cannot fill an administrator or auditor group. Choose those people under Users."
        )
    return Rule(kind=kind, value=value, group=target.name, label=label)


def build(
    new: Mapping[str, Any],
    previous: Assignment,
    groups: Mapping[str, Any],
    default_group: str,
    entra_problem: Optional[str] = None,
    now: Optional[datetime] = None,
) -> Assignment:
    """Check a setting an administrator sent and return what to store.

    ``groups`` maps slugs to groups. ``entra_problem`` says why Entra cannot be
    used at present (None = it can). Rules can be prepared all the same.
    Raises :class:`AssignmentError` with a message for the administrator.
    """
    decided_by = new.get("decided_by", previous.decided_by)
    if decided_by not in MODES:
        raise AssignmentError("decided_by must be 'mindrouter', 'both' or 'entra'.")
    trial = new.get("trial", previous.trial)
    if not isinstance(trial, bool):
        raise AssignmentError("trial must be true or false.")
    if new.get("rules") is None:
        raw_rules: Sequence[Any] = [r.as_dict() for r in previous.rules]
    else:
        raw_rules = new["rules"]
    if not isinstance(raw_rules, (list, tuple)) or not all(isinstance(r, Mapping) for r in raw_rules):
        raise AssignmentError("rules must be a list of rules.")
    if len(raw_rules) > MAX_RULES:
        raise AssignmentError(f"There can be at most {MAX_RULES} rules.")

    switching = decided_by != previous.decided_by and decided_by != MINDROUTER
    # A rule that stays as it is needs no check of its group. The group may
    # have gone or got rights by other ways (an older version, a restore);
    # decide() then refuses it, and the administrator must still be able to
    # delete the rule, correct another one, or switch back.
    unchanged = set() if switching else {(r.kind, r.value, r.group) for r in previous.rules}
    added = {r.key: r.added_at for r in previous.rules}
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    rules: list[Rule] = []
    seen: set[str] = set()
    for number, raw in enumerate(raw_rules, start=1):
        rule = _clean_rule(raw, number, groups, unchanged)
        if rule.key in seen:
            raise AssignmentError(f"Rule {number}: there is already a rule for this.")
        seen.add(rule.key)
        rules.append(replace(rule, added_at=added.get(rule.key) or stamp))
    if sum(r.kind == KIND_GROUP for r in rules) > MAX_GROUP_RULES:
        raise AssignmentError(f"There can be at most {MAX_GROUP_RULES} rules for Entra groups.")

    if decided_by != MINDROUTER:
        if not rules:
            raise AssignmentError(
                "Add at least one rule first." if previous.decided_by == MINDROUTER
                else "This is the last rule. Choose MindRouter first."
            )
        # Only a switch needs a working sign-in. Somebody whose Entra settings
        # were removed later must still be able to correct a rule.
        if entra_problem and switching:
            raise AssignmentError(entra_problem)
    if decided_by == ENTRA and switching:
        default = named(groups, default_group)
        if default is None:
            raise AssignmentError(f"The default group '{default_group}' does not exist. Create it first.")
        if default.has_admin_read:
            raise AssignmentError(
                f"The default group '{default_group}' has administrator or auditor rights, "
                "so people who fit no rule cannot be put into it."
            )
    return Assignment(
        decided_by=decided_by,
        trial=trial and bool(rules),
        revision=previous.revision + 1,
        rules=tuple(rules),
    )


def entra_problem(azure_enabled: bool, tenant_id: Optional[str]) -> Optional[str]:
    """Why Entra cannot decide about groups on this install, or None."""
    if not azure_enabled:
        return (
            "Sign-in with Microsoft Entra is not set up, so Entra cannot decide. Set AZURE_AD_CLIENT_ID, "
            "AZURE_AD_TENANT_ID and AZURE_AD_CLIENT_SECRET, then restart MindRouter."
        )
    if (tenant_id or "").strip().lower() in SHARED_TENANTS:
        return (
            "AZURE_AD_TENANT_ID lets people of other organisations sign in. Enter your own tenant's ID before "
            "Entra can decide about groups."
        )
    return None


# --- the decision --------------------------------------------------------------------


@dataclass(frozen=True)
class Decision:
    """``group`` None means: leave the person where they are."""

    group: Any = None
    set_by: Optional[str] = None
    reason: str = "keep"
    rule: Optional[Rule] = None


def first_fit(rules: Sequence[Rule], matches: Collection[str]) -> Optional[Rule]:
    return next((r for r in rules if r.key in matches), None)


def decide(
    assignment: Assignment,
    *,
    current: Any,
    matches: Optional[Collection[str]],
    groups: Mapping[str, Any],
    default: Any,
    fallback: Any,
    fallback_by: str = SET_BY_DEFAULT,
    pinned: Any = None,
    set_by: Optional[str] = None,
    unsettled: bool = False,
    mode: Optional[str] = None,
) -> Decision:
    """Which group should this person have after this sign-in?

    current      the person's group, None for a new account
    matches      keys of the rules that fit; None = Entra's answer is unknown
    groups       slug -> group
    default      the default group for Entra accounts (None if it is missing)
    fallback     what MindRouter's own rule gives: the job title's group, or
                 the default group; ``fallback_by`` says which of the two
    pinned       the group an administrator chose for this person, if any
    set_by       users.group_set_by
    unsettled    an app created the account and its group was never settled
    mode         decide as if this mode were in force (used by the preview)
    """
    mode = mode or assignment.mode
    new = current is None
    if not new and current.has_admin_read:
        return Decision(reason="privileged")

    if pinned is not None and pinned.has_admin_read:
        # Chosen when the group had no such rights, or before the person was
        # taken out of it. Signing in never makes anyone an administrator.
        pinned = None

    own = Decision(fallback, fallback_by, "own_rule")
    if mode == MINDROUTER:
        return own if new else _without_entra(current, pinned, set_by, unsettled, own)

    nowhere_else = own if mode == BOTH else Decision(default, SET_BY_DEFAULT, "no_rule_fits")
    if nowhere_else.group is not None and nowhere_else.group.has_admin_read:
        # Without an ordinary group a new account is refused, as when the
        # default group is missing.
        logger.error("group_fallback_refused", group=nowhere_else.group.name, reason="administrator or auditor group")
        ordinary = default if default is not None and not default.has_admin_read else None
        nowhere_else = replace(nowhere_else, group=ordinary, set_by=SET_BY_DEFAULT)
    if matches is None:
        return replace(nowhere_else, reason="unknown") if new else Decision(reason="unknown")
    if mode == BOTH and pinned is not None:
        return _pin(current, pinned, set_by)

    rule = first_fit(assignment.rules, matches)
    if rule is not None:
        target = groups.get(rule.group)
        if target is None or target.has_admin_read:
            logger.error("group_rule_target_refused", rule=rule.key, group=rule.group,
                         reason="missing" if target is None else "administrator or auditor group")
            return replace(nowhere_else, reason="bad_target") if new else Decision(reason="bad_target")
        return Decision(target, SET_BY_RULE, "rule", rule)

    if mode == ENTRA:
        return nowhere_else if new or nowhere_else.group is not None else Decision(reason="bad_target")
    # both, and nothing fits: MindRouter's own rule, as for anyone. Someone a
    # rule had placed has lost that group and starts again like a new person.
    if new or set_by == SET_BY_RULE:
        return nowhere_else if new or nowhere_else.group is not None else Decision(reason="bad_target")
    return _without_entra(current, pinned, set_by, unsettled, nowhere_else)


def choice_returns(current: Any, pinned: Any, set_by: Optional[str]) -> bool:
    """Does an administrator's earlier choice move this person back? Only if
    Entra had moved them away from it; a group changed by other means is left
    alone."""
    return (pinned is not None and not pinned.has_admin_read and not current.has_admin_read
            and current.id != pinned.id and set_by in (SET_BY_RULE, SET_BY_DEFAULT))


def _pin(current: Any, pinned: Any, set_by: Optional[str]) -> Decision:
    """An administrator's choice counts."""
    if current is None or choice_returns(current, pinned, set_by):
        return Decision(pinned, SET_BY_ADMIN, "chosen_by_admin")
    return Decision(reason="chosen_by_admin")


def _without_entra(current: Any, pinned: Any, set_by: Optional[str], unsettled: bool, own: Decision) -> Decision:
    if pinned is not None:
        return _pin(current, pinned, set_by)
    return own if unsettled and own.group is not None else Decision()
