############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_group_assignment.py: who decides a person's group:
#     MindRouter, Entra rules, or both
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""core/group_assignment.py, its service, and the Entra sign-in that uses them."""

import base64
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import BigInteger, Integer, MetaData, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from backend.app.core import group_assignment as ga
from backend.app.dashboard import azure_auth
from backend.app.db import crud
from backend.app.db.base import Base
from backend.app.db.models import AdminAuditLog, Group, User
from backend.app.services import group_assignment as service

FACULTY_ID = "1a2b3c4d-0000-0000-0000-000000000001"
VIP_ID = "1a2b3c4d-0000-0000-0000-000000000002"
FACULTY_RULE = {"kind": "group", "value": FACULTY_ID, "group": "faculty", "label": "AI Faculty"}
VIP_RULE = {"kind": "group", "value": VIP_ID, "group": "vip", "label": "VIP"}
STAFF_ROLE = {"kind": "role", "value": "ai.staff", "group": "staff", "label": ""}
FACULTY_KEY, VIP_KEY, STAFF_KEY = f"group:{FACULTY_ID}", f"group:{VIP_ID}", "role:ai.staff"

GROUPS = {
    name: NS(id=i, name=name, has_admin_read=name in ("admin", "auditors"))
    for i, name in enumerate(["other", "students", "staff", "faculty", "vip", "admin", "auditors"], start=1)
}


def build(new, previous=None, groups=GROUPS, default="other", problem=None):
    return ga.build(new, previous or ga.Assignment(), groups, default, problem)


# --- the decision ----------------------------------------------------------------------


def outcome(mode, current, matches, pinned=None, set_by=None, unsettled=False, fallback="students", default="other"):
    a = build({"decided_by": mode, "rules": [VIP_RULE, FACULTY_RULE, STAFF_ROLE]})
    d = ga.decide(
        a, current=GROUPS.get(current), matches=matches, groups=GROUPS, default=GROUPS.get(default),
        fallback=GROUPS[fallback], fallback_by="job_title", pinned=GROUPS.get(pinned), set_by=set_by,
        unsettled=unsettled,
    )
    return (d.group.name if d.group else None, d.set_by)


STAYS = (None, None)


@pytest.mark.parametrize("mode, kw, expected", [
    # A new account.
    ("mindrouter", dict(current=None, matches={FACULTY_KEY}), ("students", "job_title")),
    ("both", dict(current=None, matches={FACULTY_KEY}), ("faculty", "rule")),
    ("both", dict(current=None, matches=set()), ("students", "job_title")),
    ("both", dict(current=None, matches=None), ("students", "job_title")),
    ("entra", dict(current=None, matches={STAFF_KEY}), ("staff", "rule")),
    ("entra", dict(current=None, matches=set()), ("other", "default")),
    ("entra", dict(current=None, matches=None), ("other", "default")),
    # Somebody who was here before.
    ("mindrouter", dict(current="other", matches={FACULTY_KEY}), STAYS),
    ("both", dict(current="other", matches={FACULTY_KEY}), ("faculty", "rule")),
    ("both", dict(current="vip", matches=set()), STAYS),
    ("entra", dict(current="vip", matches=set()), ("other", "default")),
    # The first rule that fits decides, whatever the order of the answer.
    ("both", dict(current="other", matches=[STAFF_KEY, FACULTY_KEY, VIP_KEY]), ("vip", "rule")),
    ("both", dict(current="other", matches=[STAFF_KEY, FACULTY_KEY]), ("faculty", "rule")),
    # An unknown answer moves nobody.
    ("both", dict(current="faculty", matches=None, set_by="rule"), STAYS),
    ("entra", dict(current="faculty", matches=None, set_by="rule"), STAYS),
    # An administrator's choice wins in `both`, and is set aside in `entra`.
    ("both", dict(current="other", matches={FACULTY_KEY}, pinned="other", set_by="admin"), STAYS),
    ("entra", dict(current="other", matches={FACULTY_KEY}, pinned="other", set_by="admin"), ("faculty", "rule")),
    # Back from `entra`: the choice counts again.
    ("both", dict(current="faculty", matches={FACULTY_KEY}, pinned="vip", set_by="rule"), ("vip", "admin")),
    ("mindrouter", dict(current="other", matches=None, pinned="vip", set_by="default"), ("vip", "admin")),
    # ...but a group changed by other means is not undone.
    ("mindrouter", dict(current="staff", matches=None, pinned="vip", set_by="admin"), STAYS),
    # Signing in never gives rights: not by an old choice, whose group got
    # them later, and not by a job-title or default group that has them.
    *[(m, dict(current="faculty", matches=x, pinned=g, set_by="rule"), want)
      for g in ("admin", "auditors")
      for m, x, want in [("mindrouter", None, STAYS), ("both", {FACULTY_KEY}, ("faculty", "rule")),
                         ("entra", {FACULTY_KEY}, ("faculty", "rule"))]],
    ("both", dict(current="faculty", matches=set(), set_by="rule", fallback="admin"), ("other", "default")),
    ("both", dict(current="faculty", matches=set(), set_by="rule", fallback="auditors", default="admin"), STAYS),
    ("both", dict(current="other", matches=set(), unsettled=True, fallback="admin", default="admin"), STAYS),
    *[(m, dict(current=None, matches=x, fallback="admin", default="auditors"), (None, "default"))
      for m in ("both", "entra") for x in (set(), None)],
    ("entra", dict(current=None, matches={FACULTY_KEY}, default="admin"), ("faculty", "rule")),
    # Out of the Entra group: start again like a new person.
    ("both", dict(current="faculty", matches=set(), set_by="rule"), ("students", "job_title")),
    ("mindrouter", dict(current="faculty", matches=None, set_by="rule"), STAYS),
    # An account an app created is settled at the first sign-in, as before.
    ("mindrouter", dict(current="other", matches=None, unsettled=True), ("students", "job_title")),
    ("both", dict(current="other", matches=set(), unsettled=True), ("students", "job_title")),
    # Nobody is moved out of an administrator or auditor group.
    *[(m, dict(current=g, matches=x, set_by=by, unsettled=True), STAYS)
      for m in ga.MODES for g in ("admin", "auditors") for x in ({FACULTY_KEY}, set(), None) for by in (None, "rule")],
])
def test_who_ends_up_where(mode, kw, expected):
    assert outcome(mode, **kw) == expected


@pytest.mark.parametrize("has_admin_read", [True, None])
def test_a_rule_whose_group_became_privileged_or_went_away_moves_nobody(has_admin_read):
    """The group can get rights after the rule was saved."""
    a = build({"decided_by": "entra", "rules": [FACULTY_RULE]})
    groups = dict(GROUPS, faculty=NS(id=4, name="faculty", has_admin_read=True))
    if has_admin_read is None:
        del groups["faculty"]
    kw = dict(matches={FACULTY_KEY}, groups=groups, default=groups["other"], fallback=groups["students"])
    assert ga.decide(a, current=groups["staff"], **kw).group is None
    assert ga.decide(a, current=None, **kw).group.name == "other"


def test_a_privileged_default_group_receives_nobody():
    for default in ("admin", "auditors", None):
        a = build({"decided_by": "entra", "rules": [FACULTY_RULE]})
        d = ga.decide(a, current=GROUPS["staff"], matches=set(), groups=GROUPS,
                      default=GROUPS.get(default), fallback=GROUPS["students"])
        assert d.group is None


def test_without_rules_entra_decides_nothing():
    a = ga.Assignment(decided_by="entra", trial=True)
    assert a.mode == "mindrouter" and not a.asks_entra


@pytest.mark.parametrize("decided_by, trial, asks", [
    ("mindrouter", False, False), ("mindrouter", True, True), ("both", False, True), ("entra", False, True)])
def test_when_entra_is_asked(decided_by, trial, asks):
    assert build({"decided_by": decided_by, "trial": trial, "rules": [FACULTY_RULE]}).asks_entra is asks


# --- saving ------------------------------------------------------------------------------


def test_a_saved_setting_reads_back_the_same():
    a = build({"decided_by": "both", "rules": [FACULTY_RULE, STAFF_ROLE]})
    assert ga.parse_stored(json.loads(json.dumps(a.as_dict()))) == a
    assert a.revision == 1 and [r.key for r in a.rules] == [FACULTY_KEY, STAFF_KEY]


@pytest.mark.parametrize("raw", [
    None, 5, [], "both", {}, {"decided_by": "everyone"}, {"decided_by": "entra", "rules": [{"kind": "group"}]},
    {"decided_by": "entra", "rules": 3}, {"decided_by": "entra", "rules": [dict(FACULTY_RULE, kind="name")]},
    {"decided_by": "entra", "rules": [dict(FACULTY_RULE, value=7)]}, {"decided_by": ["entra"]},
])
def test_a_damaged_setting_means_mindrouter_decides(raw):
    assert ga.parse_stored(raw) == ga.Assignment()


def test_ids_are_stored_in_one_form_and_roles_as_they_are():
    a = build({"rules": [dict(FACULTY_RULE, value=f" {{{FACULTY_ID.upper()}}} "), dict(STAFF_ROLE, value=" AI.Staff ")]})
    assert [r.value for r in a.rules] == [FACULTY_ID, "AI.Staff"]


@pytest.mark.parametrize("new, message", [
    ({"decided_by": "everyone"}, "decided_by"),
    ({"trial": "yes"}, "trial"),
    ({"rules": "x"}, "list"),
    ({"rules": ["x"]}, "list"),
    ({"rules": [dict(FACULTY_RULE, kind="name")]}, "kind"),
    ({"rules": [dict(FACULTY_RULE, value="AI Faculty")]}, "not an object ID"),
    ({"rules": [dict(FACULTY_RULE, value=3)]}, "must be text"),
    ({"rules": [dict(STAFF_ROLE, value="")]}, "role's value"),
    ({"rules": [dict(STAFF_ROLE, value="ai staff")]}, "no spaces"),
    ({"rules": [dict(FACULTY_RULE, group="nobody")]}, "no MindRouter group"),
    ({"rules": [dict(FACULTY_RULE, group="admin")]}, "administrator or auditor"),
    ({"rules": [dict(FACULTY_RULE, group="auditors")]}, "administrator or auditor"),
    ({"rules": [dict(FACULTY_RULE, label="x" * 101)]}, "100 characters"),
    ({"rules": [FACULTY_RULE, dict(FACULTY_RULE, value=FACULTY_ID.upper())]}, "already a rule"),
    ({"rules": [dict(FACULTY_RULE, value=f"1a2b3c4d-0000-0000-0000-{i:012d}") for i in range(21)]}, "at most 20"),
    ({"rules": [dict(STAFF_ROLE, value=f"r{i}") for i in range(101)]}, "at most 100"),
    ({"decided_by": "entra", "rules": []}, "at least one rule"),
    ({"decided_by": "both"}, "at least one rule"),
])
def test_what_cannot_be_saved(new, message):
    with pytest.raises(ga.AssignmentError, match=message):
        build(new)


def test_the_last_rule_stays_while_entra_decides():
    a = build({"decided_by": "both", "rules": [FACULTY_RULE]})
    with pytest.raises(ga.AssignmentError, match="last rule"):
        build({"rules": []}, a)
    assert build({"decided_by": "mindrouter", "rules": []}, a).rules == ()


def test_entra_only_needs_an_ordinary_default_group():
    for default in ("nobody", "admin", "auditors"):
        with pytest.raises(ga.AssignmentError, match="default group"):
            build({"decided_by": "entra", "rules": [FACULTY_RULE]}, default=default)


def test_rules_can_be_prepared_and_corrected_without_entra_but_not_switched_on():
    prepared = build({"rules": [FACULTY_RULE]}, problem="not set up")
    with pytest.raises(ga.AssignmentError, match="not set up"):
        build({"decided_by": "both"}, prepared, problem="not set up")
    running = build({"decided_by": "both"}, prepared)
    assert len(build({"rules": [FACULTY_RULE, STAFF_ROLE]}, running, problem="not set up").rules) == 2


@pytest.mark.parametrize("broken", ["gone", "privileged"])
def test_rules_whose_group_broke_can_still_be_tidied_up(broken):
    """An older version or a restore can take the group away or give it rights."""
    running = build({"decided_by": "both", "rules": [VIP_RULE, FACULTY_RULE, STAFF_ROLE]})
    now = dict(GROUPS)
    for name in ("vip", "faculty"):
        del now[name]
        if broken == "privileged":
            now[name] = NS(id=9, name=name, has_admin_read=True)
    kept = [r.as_dict() for r in running.rules]
    assert len(build({"rules": kept[1:]}, running, now).rules) == 2
    assert build({"rules": [dict(kept[0], group="staff"), *kept[1:]]}, running, now).rules[0].group == "staff"
    back = build({"decided_by": "mindrouter"}, running, now)
    assert back.decided_by == "mindrouter"
    # But nothing new may point there, and a switch checks every rule.
    with pytest.raises(ga.AssignmentError):
        build({"rules": [*kept, dict(STAFF_ROLE, value="x", group="vip")]}, running, now)
    with pytest.raises(ga.AssignmentError):
        build({"decided_by": "entra"}, back, now)


def test_groups_are_found_as_the_database_finds_them():
    for name in ("other", "Other", "OTHER  "):
        assert ga.named(GROUPS, name) is GROUPS["other"]
    assert ga.named(GROUPS, "others") is ga.named(GROUPS, None) is ga.named(GROUPS, "") is None
    assert build({"rules": [dict(VIP_RULE, group="VIP")]}).rules[0].group == "vip"
    assert build({"decided_by": "entra", "rules": [VIP_RULE]}, default="Other").mode == "entra"


def test_only_a_new_rule_gets_a_new_date():
    first = build({"rules": [FACULTY_RULE]})
    second = build({"rules": [STAFF_ROLE, dict(FACULTY_RULE, group="staff", label="renamed")]}, first)
    assert second.rules[1].added_at == first.rules[0].added_at < second.rules[0].added_at


@pytest.mark.parametrize("enabled, tenant, usable", [
    (True, "1a2b3c4d-0000-0000-0000-0000000000aa", True), (True, "your-site.edu", True), (False, None, False),
    (True, "common", False), (True, " Organizations ", False), (True, "consumers", False)])
def test_when_entra_can_decide(enabled, tenant, usable):
    assert (ga.entra_problem(enabled, tenant) is None) is usable


# --- what Entra answers --------------------------------------------------------------------


def token(**claims):
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{body}.sig"


@pytest.mark.parametrize("id_token, roles", [
    (token(roles=["ai.staff", 3]), ["ai.staff"]), (token(roles="ai.staff"), ["ai.staff"]), (token(sub="x"), []),
    (None, None), ("", None), ("nonsense", None), ("a.b.c", None), (token(roles={"a": 1}), None),
])
def test_no_role_and_no_answer_are_different(id_token, roles):
    assert azure_auth._roles_from_id_token(id_token) == roles


async def ask(rules, handler, id_token=None):
    a = build({"decided_by": "both", "rules": rules})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as graph:
        return await azure_auth._fitting_rules(graph, "at", id_token, a)


async def test_entra_is_asked_once_and_only_about_groups_with_a_rule():
    seen = []

    def handler(request):
        seen.append((str(request.url), json.loads(request.content), request.headers["authorization"]))
        return httpx.Response(200, json={"value": [FACULTY_ID.upper(), "1a2b3c4d-0000-0000-0000-00000000ffff"]})

    assert await ask([FACULTY_RULE, VIP_RULE, STAFF_ROLE], handler, token(roles=["ai.staff", "x"])) == (
        {FACULTY_KEY, STAFF_KEY}, [], None)
    assert seen == [("https://graph.microsoft.com/v1.0/me/checkMemberGroups",
                     {"groupIds": [FACULTY_ID, VIP_ID]}, "Bearer at")]


async def test_role_rules_alone_need_no_question():
    def handler(request):
        raise AssertionError("asked")

    assert await ask([STAFF_ROLE], handler, token(sub="x")) == (set(), [], None)


@pytest.mark.parametrize("status", [400, 404])
async def test_one_id_entra_refuses_does_not_stop_the_other_rules(status):
    def handler(request):
        ids = json.loads(request.content)["groupIds"]
        return httpx.Response(status) if VIP_ID in ids else httpx.Response(200, json={"value": ids})

    fitting, refused, problem = await ask([VIP_RULE, FACULTY_RULE], handler)
    assert fitting == {FACULTY_KEY} and refused == [VIP_KEY]
    assert "VIP" in problem and "Nobody is moved" not in problem


def _raise(exc):
    def handler(request):
        raise exc

    return handler


@pytest.mark.parametrize("handler, said", [
    (lambda r: httpx.Response(403), "User.Read"), (lambda r: httpx.Response(401), "User.Read"),
    (lambda r: httpx.Response(429), "429"), (lambda r: httpx.Response(503), "503"),
    (lambda r: httpx.Response(400), "none of the group IDs"),
    (lambda r: httpx.Response(200, text="<html>"), "could not be read"),
    (lambda r: httpx.Response(200, json=[]), "could not be read"),
    (lambda r: httpx.Response(200, json={"value": None}), "could not be read"),
    (_raise(httpx.ConnectError("secret host")), "ConnectError"), (_raise(httpx.ReadTimeout("x")), "within 5 seconds"),
])
async def test_trouble_means_unknown_and_never_an_error(handler, said):
    fitting, _, problem = await ask([FACULTY_RULE], handler)
    assert fitting is None and said in problem and "secret host" not in problem
    assert problem.endswith("Nobody is moved without an answer.")


async def test_half_an_answer_is_unknown():
    """The role fits, but the group rule above it could not be checked."""
    fitting, _, _ = await ask([FACULTY_RULE, STAFF_ROLE], lambda r: httpx.Response(500), token(roles=["ai.staff"]))
    assert fitting is None
    fitting, _, problem = await ask([FACULTY_RULE, STAFF_ROLE],
                                    lambda r: httpx.Response(200, json={"value": [FACULTY_ID]}), "broken")
    assert fitting is None and "token" in problem


async def test_a_slow_answer_does_not_hold_up_the_sign_in(monkeypatch):
    import asyncio

    monkeypatch.setattr(azure_auth, "GROUP_LOOKUP_SECONDS", 0.05)

    async def handler(request):
        await asyncio.sleep(5)

    assert (await ask([FACULTY_RULE], handler))[0] is None


# --- signing in ----------------------------------------------------------------------------


@pytest.fixture
async def db():
    # SQLite numbers only INTEGER keys by itself; see test_bootstrap_cli.py.
    copy = MetaData()
    for name in ("groups", "users", "quotas", "app_config", "admin_audit_log"):
        for column in Base.metadata.tables[name].to_metadata(copy).primary_key.columns:
            if isinstance(column.type, BigInteger):
                column.type = Integer()
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(copy.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        for name in ("other", "students", "staff", "faculty", "vip", "admin"):
            session.add(Group(name=name, display_name=name.title(), token_budget=0, is_admin=name == "admin"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest.fixture
def entra_ready(monkeypatch):
    monkeypatch.setattr(service, "current_entra_problem", lambda: None)


async def switch(db, decided_by, rules=(VIP_RULE, FACULTY_RULE), **more):
    a = await service.save(db, {"decided_by": decided_by, "rules": list(rules), **more}, actor_id=None)
    await db.commit()
    return a


OID = "aaaaaaaa-0000-0000-0000-000000000001"


async def sign_in(db, matches="not asked", direct=True, title="Professor of Law", **more):
    profile = {"id": OID, "mail": "p@example.edu", "displayName": "P", "jobTitle": title, **more}
    if matches != "not asked":
        profile["directoryMatches"] = matches
    user = await azure_auth.find_or_create_azure_user(db, profile, direct=direct)
    await db.commit()
    await db.refresh(user, ["group"])
    return user


async def moves(db):
    rows = (await db.execute(select(AdminAuditLog).where(AdminAuditLog.action == "user.group_at_sign_in"))).scalars()
    return list(rows)


async def choose(db, user, name, **kw):
    group = await crud.get_group_by_name(db, name)
    await crud.update_user(db, user.id, group_id=group.id, **kw)
    await db.commit()


async def test_by_default_everything_is_as_before(db):
    user = await sign_in(db)
    assert (user.group.name, user.group_set_by) == ("faculty", "job_title")
    again = await sign_in(db, {VIP_KEY}, title="Student")
    assert again.group.name == "faculty" and again.directory_checked_at is None and await moves(db) == []


async def test_entra_moves_someone_and_it_is_on_record(db, entra_ready):
    await sign_in(db, title=None)
    await switch(db, "both")
    user = await sign_in(db, {FACULTY_KEY}, title="Secret title")
    assert (user.group.name, user.group_set_by, user.role.value) == ("faculty", "rule", "faculty")
    (row,) = await moves(db)
    assert (row.user_id, row.entity_id, row.detail) == (None, str(user.id), "rule: AI Faculty")
    assert row.after_value == {"group_id": user.group_id, "group_set_by": "rule"}
    assert "Secret title" not in json.dumps([row.before_value, row.after_value, row.detail])
    await sign_in(db, {FACULTY_KEY})
    assert len(await moves(db)) == 1, "a sign-in that changes nothing leaves no entry"


async def test_an_administrators_choice_survives_a_time_with_entra_only(db, entra_ready):
    user = await sign_in(db)
    await choose(db, user, "vip")
    await switch(db, "both", rules=[FACULTY_RULE])
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "vip"
    await switch(db, "entra", rules=[FACULTY_RULE])
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "faculty"
    for mode in ("both", "mindrouter"):
        await switch(db, "entra", rules=[FACULTY_RULE])
        assert (await sign_in(db, set())).group.name == "other"
        await switch(db, mode, rules=[FACULTY_RULE])
        back = await sign_in(db, {FACULTY_KEY})
        assert (back.group.name, back.group_set_by) == ("vip", "admin")


async def test_saving_a_profile_is_not_choosing_a_group(db):
    user = await sign_in(db)
    await choose(db, user, "faculty", full_name="New Name")
    assert user.full_name == "New Name" and user.pinned_group_id is None and user.group_set_by == "job_title"
    await choose(db, user, "faculty", pin_group=True)
    assert user.pinned_group_id == user.group_id and user.group_set_by == "admin"


async def test_an_unknown_answer_changes_nothing_and_keeps_the_last_one(db, entra_ready):
    await sign_in(db, title=None)
    await switch(db, "entra")
    await sign_in(db, {VIP_KEY})
    user = await sign_in(db, None)
    assert user.group.name == "vip" and user.directory_matches == [VIP_KEY]
    # Not asked at all, because the setting changed during the sign-in: the same.
    assert (await sign_in(db)).group.name == "vip"


async def test_the_trial_remembers_the_answer_and_moves_nobody(db, entra_ready):
    await sign_in(db, title=None)
    await switch(db, "mindrouter", trial=True)
    user = await sign_in(db, {FACULTY_KEY})
    assert user.group.name == "other" and user.directory_matches == [FACULTY_KEY] and await moves(db) == []


async def test_an_app_never_moves_anyone(db, entra_ready):
    """An app refreshing the account is not the person signing in."""
    await sign_in(db, title=None)
    await switch(db, "entra")
    user = await sign_in(db, {VIP_KEY}, direct=False)
    assert user.group.name == "other" and user.directory_checked_at is None
    await choose(db, user, "vip")
    await sign_in(db, set())
    await switch(db, "mindrouter")
    assert (await sign_in(db, direct=False)).group.name == "other"
    assert (await sign_in(db)).group.name == "vip"


async def test_an_app_gives_no_new_account_administrator_rights(db, entra_ready):
    """The page says such people cannot sign in: that holds for an app's new accounts, too."""
    profile = {"id": OID, "mail": "p@example.edu", "displayName": "P"}
    other = await crud.get_group_by_name(db, "other")
    for mode in ("both", "entra"):
        other.is_admin = False
        await switch(db, mode)
        other.is_admin = True
        await db.commit()
        for direct in (False, True):
            assert await azure_auth.find_or_create_azure_user(db, profile, direct=direct) is None, (mode, direct)
    await switch(db, "mindrouter")
    assert (await sign_in(db, title=None, direct=False)).group.name == "other", "as before"


@pytest.mark.parametrize("mode, group", [("both", "staff"), ("entra", "other")])
async def test_an_app_creates_accounts_as_if_entra_had_not_answered(db, entra_ready, mode, group):
    await switch(db, mode)
    user = await sign_in(db, direct=False, title="Staff scientist")
    assert (user.group.name, user.directory_checked_at) == (group, None)
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "faculty", "the first sign-in in person decides"


async def test_an_account_an_app_created_is_settled_at_the_first_sign_in(db, entra_ready):
    user = await sign_in(db, direct=False, title=None)
    user.group_classified = False
    await db.commit()
    assert (await sign_in(db, title=None)).group_classified is False, "no job title: still waiting"
    user = await sign_in(db, title="Staff scientist")
    assert (user.group.name, user.group_set_by, user.group_classified) == ("staff", "job_title", True)



async def test_an_administrators_choice_settles_an_account_an_app_created(db):
    user = await sign_in(db, direct=False, title=None)
    user.group_classified = False
    await db.commit()
    await choose(db, user, "other", pin_group=True)
    user = await sign_in(db, title="Staff scientist")
    assert (user.group.name, user.group_classified) == ("other", True)


async def test_an_administrator_stays_one(db, entra_ready):
    user = await sign_in(db)
    await choose(db, user, "admin")
    await switch(db, "entra")
    for matches in ({FACULTY_KEY}, set(), None):
        assert (await sign_in(db, matches)).group.name == "admin"


async def test_a_refused_id_counts_as_it_did_the_last_time(db, entra_ready):
    """A mistyped id or a deleted Entra group must not take a group away."""
    await switch(db, "entra")
    assert (await sign_in(db, {VIP_KEY, FACULTY_KEY})).group.name == "vip"
    user = await sign_in(db, {FACULTY_KEY}, directoryRefused=[VIP_KEY])
    assert user.group.name == "vip" and user.directory_matches == [FACULTY_KEY, VIP_KEY]
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "faculty"
    assert (await sign_in(db, {FACULTY_KEY}, directoryRefused=[VIP_KEY])).group.name == "faculty", "nobody new gets it"


async def test_an_answer_to_older_rules_is_no_answer(db, entra_ready):
    """An administrator adds a rule while Entra is being asked."""
    await switch(db, "entra", rules=[FACULTY_RULE])
    await sign_in(db, {FACULTY_KEY}, directoryAsked=[FACULTY_KEY])
    await switch(db, "entra", rules=[VIP_RULE])
    user = await sign_in(db, {FACULTY_KEY}, directoryAsked=[FACULTY_KEY])
    assert user.group.name == "faculty" and user.directory_matches == [FACULTY_KEY]
    assert (await sign_in(db, set(), directoryAsked=[FACULTY_KEY, VIP_KEY])).group.name == "other"


async def test_the_default_group_is_found_in_any_letter_case(db, monkeypatch):
    settings = NS(azure_ad_default_group="Other")
    for module in (azure_auth, service):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    assert (await sign_in(db, title=None)).group.name == "other"


async def test_the_role_follows_the_job_title_even_without_its_group(db, entra_ready):
    await crud.delete_group(db, (await crud.get_group_by_name(db, "faculty")).id)
    user = await sign_in(db)
    assert (user.group.name, user.role.value) == ("other", "faculty")


async def test_with_exceptions_a_job_title_may_arrive_later(db, entra_ready):
    await switch(db, "both")
    await sign_in(db, direct=False, title=None)
    user = (await db.execute(select(User))).scalar_one()
    user.group_classified = False  # as apps_api.py marks it
    await db.commit()
    assert (await sign_in(db, set(), title=None)).group.name == "other"
    user = await sign_in(db, set())
    assert (user.group.name, user.group_classified) == ("faculty", True)


@pytest.mark.parametrize("tenant, asked", [("1a2b3c4d-0000-0000-0000-0000000000aa", True), ("organizations", False)])
async def test_entra_is_not_asked_when_other_organisations_may_sign_in(db, entra_ready, monkeypatch, tenant, asked):
    """The whole callback. Somebody else's administrator could hand out our role."""
    await switch(db, "both", rules=[dict(STAFF_ROLE, group="vip")])
    monkeypatch.setattr(service, "current_entra_problem", lambda: ga.entra_problem(True, tenant))
    noted = AsyncMock()
    monkeypatch.setattr(service, "note_lookup", noted)

    def microsoft(request):
        if request.url.path.endswith("/token"):
            return httpx.Response(200, json={"access_token": "at", "id_token": token(roles=["ai.staff"])})
        return httpx.Response(200, json={"id": OID, "mail": "p@example.edu", "displayName": "P", "jobTitle": None})

    client = httpx.AsyncClient
    monkeypatch.setattr(azure_auth.httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(microsoft), **kw))
    state = azure_auth._get_serializer().dumps("x")
    answer = await azure_auth.azure_callback(
        NS(cookies={"azure_oauth_state": state}), code="c", state=state, error=None, error_description=None, db=db)
    assert answer.status_code == 302 and "error" not in answer.headers["location"]
    user = (await db.execute(select(User))).scalar_one()
    group = await crud.get_group_by_id(db, user.group_id)
    assert (group.name, user.directory_checked_at is not None) == (("vip", True) if asked else ("other", False))
    assert noted.await_count == asked


@pytest.mark.parametrize("answer, said", [
    (httpx.Response(401, json={"error": "invalid_client", "error_codes": [7000222],
                               "error_description": "AADSTS7000222: the-secret the-code"}),
     "status=401 error=invalid_client error_codes=7000222"),
    (httpx.Response(400, json={"error": "invalid_grant the-code", "error_codes": ["the-secret", 70008, 54005]}),
     "status=400 error=None error_codes=70008,54005"),
    (httpx.Response(400, json={"error": {"code": "the-code"}, "error_codes": "the-secret"}),
     "status=400 error=None error_codes=None"),
    (httpx.Response(502, text="<html>the-code</html>"), "status=502 error=None error_codes=None"),
    (httpx.Response(500, json=["the-code"]), "status=500 error=None error_codes=None"),
])
async def test_the_log_says_why_entra_refused_the_code(db, monkeypatch, caplog, answer, said):
    """An expired secret must be recognizable, and nothing that was sent may be in the log."""
    monkeypatch.setattr(azure_auth.get_settings(), "azure_ad_client_secret", "the-secret")
    client = httpx.AsyncClient
    monkeypatch.setattr(azure_auth.httpx, "AsyncClient",
                        lambda **kw: client(transport=httpx.MockTransport(lambda request: answer), **kw))
    state = azure_auth._get_serializer().dumps("x")
    with caplog.at_level("INFO"):
        page = await azure_auth.azure_callback(
            NS(cookies={"azure_oauth_state": state}), code="the-code", state=state, error=None,
            error_description=None, db=db)
    assert page.headers["location"] == "/login?error=Failed+to+exchange+authorization+code"
    (line,) = [r.getMessage() for r in caplog.records if r.name == azure_auth.__name__]
    assert line == f"sso_code_refused provider=azure {said}"
    assert "the-code" not in caplog.text and "the-secret" not in caplog.text


# --- groups with rules -----------------------------------------------------------------------


async def test_a_group_with_rules_cannot_be_deleted_or_get_rights(db, entra_ready):
    await switch(db, "entra")
    vip, other = [await crud.get_group_by_name(db, n) for n in ("vip", "other")]
    with pytest.raises(ga.AssignmentError, match="2 Entra rules point|1 Entra rule points"):
        await crud.delete_group(db, vip.id)
    for group in (vip, other):
        for right in ("is_admin", "is_auditor"):
            with pytest.raises(ga.AssignmentError, match="administrator or auditor"):
                await crud.update_group(db, group.id, **{right: True})
    assert (await crud.update_group(db, vip.id, display_name="V", is_admin=False)).display_name == "V"
    await switch(db, "mindrouter", rules=[FACULTY_RULE])
    assert (await crud.update_group(db, other.id, is_auditor=True)).is_auditor is True
    assert await crud.delete_group(db, vip.id) is True


async def test_people_a_rule_placed_do_not_get_rights_after_it_is_gone(db, entra_ready):
    await switch(db, "both")
    user = await sign_in(db, {VIP_KEY})
    vip = user.group
    await switch(db, "mindrouter", rules=[])
    with pytest.raises(ga.AssignmentError, match="put 1 person into this group"):
        await crud.update_group(db, vip.id, is_admin=True)
    await choose(db, user, "staff")
    assert (await crud.update_group(db, vip.id, is_admin=True)).is_admin is True


async def test_an_old_choice_gives_no_rights(db, entra_ready):
    """Chosen for vip, moved by Entra, and only then vip becomes an
    administrator group: signing in must not make this person one."""
    user = await sign_in(db)
    await choose(db, user, "vip")
    await switch(db, "entra", rules=[FACULTY_RULE])
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "faculty"
    vip = await crud.get_group_by_name(db, "vip")
    await crud.update_group(db, vip.id, is_admin=True)
    for mode in ("mindrouter", "both", "entra"):
        await switch(db, mode, rules=[FACULTY_RULE])
        assert (await sign_in(db, {FACULTY_KEY})).group.name == "faculty"
    # Given by mistake and taken back: the choice was not lost.
    await crud.update_group(db, vip.id, is_admin=False)
    await switch(db, "both", rules=[FACULTY_RULE])
    assert (await sign_in(db, {FACULTY_KEY})).group.name == "vip"


async def test_a_chosen_group_that_a_rule_gave_too_may_get_rights(db, entra_ready):
    user = await sign_in(db)
    await choose(db, user, "vip")
    await switch(db, "entra", rules=[VIP_RULE])
    user = await sign_in(db, {VIP_KEY})
    assert user.group_set_by == "rule"
    await switch(db, "mindrouter", rules=[])
    assert (await crud.update_group(db, user.group_id, is_auditor=True)).is_auditor is True


async def test_the_default_group_stays_while_only_entra_decides(db, entra_ready):
    other = await crud.get_group_by_name(db, "other")
    await switch(db, "entra")
    with pytest.raises(ga.AssignmentError, match="fits no Entra rule"):
        await crud.delete_group(db, other.id)
    await switch(db, "both")
    assert await crud.delete_group(db, other.id) is True


async def test_rules_too_long_to_store_are_refused(db, entra_ready):
    many = [dict(STAFF_ROLE, value=f"r{i}", label="я" * 100) for i in range(100)]
    with pytest.raises(ga.AssignmentError, match="too long"):
        await switch(db, "mindrouter", rules=many)


async def test_saving_forgets_an_old_failure(db, entra_ready):
    await switch(db, "both")
    await crud.set_config(db, service.STATUS_KEY, {"reason": "x", "count": 1})
    await switch(db, "both", rules=[FACULTY_RULE])
    assert await service.lookup_status(db) is None


async def test_deleting_a_group_forgets_it_as_a_choice(db, entra_ready):
    user = await sign_in(db)
    await choose(db, user, "vip")
    await switch(db, "entra", rules=[FACULTY_RULE])
    user = await sign_in(db, {FACULTY_KEY})
    assert await crud.delete_group(db, user.pinned_group_id) is True
    await db.refresh(user)
    assert user.pinned_group_id is None


async def test_releasing_a_choice(db, entra_ready):
    user = await sign_in(db)
    await choose(db, user, "vip")
    await service.release(db, user)
    assert user.pinned_group_id is None and user.group_set_by == "default"
    assert (await crud.get_group_by_id(db, user.group_id)).name == "vip", "until the next sign-in decides"
    await choose(db, user, "admin")
    await service.release(db, user)
    assert (await crud.get_group_by_id(db, user.group_id)).name == "other", "rights end at once"


# --- saving through the service ---------------------------------------------------------------


async def test_two_administrators_do_not_overwrite_each_other(db, entra_ready):
    first = await switch(db, "both")
    with pytest.raises(ga.StaleRevision):
        await service.save(db, {"revision": first.revision - 1, "decided_by": "entra"}, actor_id=None)
    assert (await service.save(db, {"revision": first.revision, "decided_by": "entra"}, actor_id=None)).revision == 2
    rows = (await db.execute(select(AdminAuditLog).where(AdminAuditLog.action == "group_assignment.update"))).scalars().all()
    assert [r.after_value["decided_by"] for r in rows] == ["both", "entra"]


@pytest.mark.parametrize("error, stale", [
    (OperationalError("", {}, Exception(1020, "Record has changed since last read")), True),
    (OperationalError("", {}, Exception(1213, "Deadlock")), True),
    (IntegrityError("", {}, Exception(1062, "Duplicate entry")), True),
    (OperationalError("", {}, Exception(2013, "Lost connection")), False),
])
async def test_what_mariadb_says_about_two_saves_at_once_is_explained(db, entra_ready, monkeypatch, error, stale):
    monkeypatch.setattr(crud, "set_config", AsyncMock(side_effect=error))
    with pytest.raises(ga.StaleRevision if stale else OperationalError):
        await switch(db, "both")


async def test_the_person_is_locked_at_the_start_of_a_transaction(db, monkeypatch):
    """Otherwise newer MariaDB fails one of two sign-ins at the same moment."""
    await sign_in(db)
    refresh, began_earlier = db.refresh, []

    async def watched(person, attributes=None, with_for_update=None):
        if with_for_update:
            began_earlier.append(db.in_transaction())
        return await refresh(person, attributes, with_for_update=with_for_update)

    monkeypatch.setattr(db, "refresh", watched)
    await sign_in(db)
    assert began_earlier == [False]


async def test_the_preview_shows_each_choice(db, entra_ready):
    await sign_in(db, title=None)
    a = await switch(db, "mindrouter", trial=True)
    counts = {m: service.preview_counts(r) for m, r in (await service.preview(db, a)).items()}
    assert counts["mindrouter"] == {"stay": 1, "move": 0, "unknown": 0}
    assert counts["both"] == counts["entra"] == {"stay": 0, "move": 0, "unknown": 1}

    user = await sign_in(db, {FACULTY_KEY})
    rows = (await service.preview(db, a))["both"]
    assert [(r.now.name, r.then.name, r.reason) for r in rows] == [("other", "faculty", "rule")]
    assert (await service.people_per_rule(db)) == {FACULTY_KEY: 1}

    # Asked before the newest rule was added: not known yet.
    user.directory_checked_at = datetime.now(timezone.utc) - timedelta(days=1)
    await db.commit()
    assert service.preview_counts((await service.preview(db, a))["both"])["unknown"] == 1


async def test_the_preview_does_not_guess_an_unsettled_account(db, entra_ready):
    """The job title decides at the first own sign-in, and is not stored."""
    user = await sign_in(db, direct=False)
    user.group_classified = False
    a = await switch(db, "mindrouter")
    assert service.preview_counts((await service.preview(db, a))["mindrouter"]) == {"stay": 0, "move": 0, "unknown": 1}
    await switch(db, "mindrouter", trial=True)
    await sign_in(db, title="Student", matches=None)
    user.group_classified = False  # as if that had been an app, too
    await db.commit()
    assert service.preview_counts((await service.preview(db, a))["mindrouter"])["unknown"] == 1, "no answer yet"
    await sign_in(db, set(), title=None)  # in person, and no job title decided
    assert service.preview_counts((await service.preview(db, a))["mindrouter"]) == {"stay": 1, "move": 0, "unknown": 0}
