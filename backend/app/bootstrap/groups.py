############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# groups.py: show or set who decides a person's group
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Show or set who decides a person's group, and the rules for it.

For the installer, which asks these questions before anybody can open the
admin page::

    docker compose -f docker-compose.prod.yml run --rm -T app \\
        python -m backend.app.bootstrap groups --decided-by both --rule OBJECT-ID=faculty

Everything is checked and recorded as if it came from that page
(services/group_assignment.py). Rules that are there already are never
replaced from here: somebody put them in order on the page.
"""

from collections.abc import Sequence

from sqlalchemy import func, select

from backend.app.core.group_assignment import (
    KIND_GROUP,
    MINDROUTER,
    Assignment,
    AssignmentError,
    build,
)
from backend.app.db.models import User
from backend.app.services import group_assignment as service
from backend.app.settings import get_settings


class OtherRules(Exception):
    """There are rules already, and they are not the ones given."""


async def show(db) -> list[str]:
    """The setting, how many people have signed in with Entra, and the groups
    that rules can lead into, as plain lines for install.sh."""
    setting = await service.load(db)
    people = (
        await db.execute(select(func.count(User.id)).where(User.azure_oid.is_not(None), User.deleted_at.is_(None)))
    ).scalar_one()
    groups = sorted((await service.groups_by_name(db)).values(), key=lambda g: g.id)
    return [
        f"decided_by={setting.decided_by}",
        f"trial={'yes' if setting.trial else 'no'}",
        f"rules={len(setting.rules)}",
        f"entra_people={people}",
        # The name ends at the first space. The few groups whose own name has
        # one can be chosen on the admin page.
        *(f"group={g.name} {' '.join(g.display_name.split())}" for g in groups
          if not g.has_admin_read and g.name.split() == [g.name]),
    ]


def _parsed(given: Sequence[str]) -> list[dict[str, str]]:
    rules = []
    for number, text in enumerate(given, start=1):
        value, separator, group = text.partition("=")
        if not separator:
            raise AssignmentError(f"Rule {number}: write it as OBJECT-ID=GROUP.")
        rules.append({"kind": KIND_GROUP, "value": value, "group": group})
    return rules


def _same_rules(one: Assignment, other: Assignment) -> bool:
    return [(r.key, r.group) for r in one.rules] == [(r.key, r.group) for r in other.rules]


async def change(db, decided_by: str | None = None, trial: bool = False, given: Sequence[str] = ()) -> bool:
    """Save what was given; the caller commits. False: it is so already.

    Raises AssignmentError with the reason, or OtherRules.
    """
    now = await service.load(db)
    new = {
        "revision": now.revision,
        "decided_by": decided_by or now.decided_by,
        # As on the page: choosing who decides ends a trial, unless it is asked for.
        "trial": trial or (now.trial and not decided_by),
    }
    if given:
        rules = _parsed(given)
        checked = build({"rules": rules}, now, await service.groups_by_name(db), default_group="")
        if not now.rules:
            new["rules"] = rules
        elif not _same_rules(checked, now):
            there_are = "there is 1 rule" if len(now.rules) == 1 else f"there are {len(now.rules)} rules"
            site = (get_settings().app_base_url or "").rstrip("/")
            raise OtherRules(f"{there_are} already, so nothing was changed. Change rules here: {site}/admin/group-rules")
    if trial and new["decided_by"] != MINDROUTER:
        raise AssignmentError("Rules can be tried only while MindRouter decides.")
    if trial and not (given or now.rules):
        raise AssignmentError("Add at least one rule first.")
    if "rules" not in new and (new["decided_by"], new["trial"]) == (now.decided_by, now.trial):
        return False
    await service.save(db, new, actor_id=None, detail="set with python -m backend.app.bootstrap groups")
    return True
