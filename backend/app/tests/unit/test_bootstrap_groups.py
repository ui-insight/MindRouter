############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_bootstrap_groups.py: python -m backend.app.bootstrap groups
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The install-time command for who decides a person's group, called through
its command line, against the in-memory database of test_group_assignment.py."""

import asyncio
import importlib.util
import io
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import async_sessionmaker

from backend.app.bootstrap.__main__ import main
from backend.app.core import group_assignment as ga
from backend.app.db import schema_version, session
from backend.app.db.models import AdminAuditLog, Group
from backend.app.services import group_assignment as service
from backend.app.settings import get_settings
from backend.app.tests.unit.test_group_assignment import (  # noqa: F401
    FACULTY_ID,
    STAFF_ROLE,
    VIP_ID,
    VIP_RULE,
    db,
    entra_ready,
    sign_in,
    switch,
)

FACULTY, VIP = f"{FACULTY_ID}=faculty", f"{VIP_ID}=vip"
MIGRATIONS = Path(schema_version.MIGRATIONS_DIR) / "versions"

# What the installer offers before there is a database to ask: the ordinary
# groups of a new one, as `groups` prints them, in the order of its question.
# A list in install.sh must be the same as this one.
FRESH_GROUPS = [
    "students Students",
    "staff Staff",
    "faculty Faculty",
    "researchers Researchers",
    "nerds Nerds",
    "other Other",
]


@pytest.fixture
def schema(monkeypatch):
    status = NS(state="current")
    monkeypatch.setattr(schema_version, "check_schema_sync",
                        lambda url: schema_version.SchemaStatus(status.state, ("100",), ("101",), error="refused"))
    return status


@pytest.fixture
def groups(db, schema, monkeypatch):  # noqa: F811
    """Call `groups` with these options: (exit status, stdout, stderr)."""
    monkeypatch.setattr(session, "AsyncSessionLocal", async_sessionmaker(db.bind, expire_on_commit=False))
    monkeypatch.setattr(session, "async_engine", NS(dispose=AsyncMock()))

    async def call(*options):
        out, err = io.StringIO(), io.StringIO()
        with monkeypatch.context() as m:
            m.setattr(sys, "stdout", out)
            m.setattr(sys, "stderr", err)
            # In a thread, because the command starts an event loop of its own.
            code = await asyncio.to_thread(main, ["groups", *options])
        return code, out.getvalue(), err.getvalue()

    return call


async def stored(db):  # noqa: F811
    a = await service.load(db)
    return a.decided_by, a.trial, [f"{r.value}={r.group}" for r in a.rules]


NOTHING = ("mindrouter", False, [])


# --- showing ---------------------------------------------------------------------------


async def test_it_shows_plain_lines_and_no_group_with_rights(db, groups):  # noqa: F811
    db.add_all([
        Group(name="auditor", display_name="Auditor", token_budget=0, is_auditor=True),
        Group(name="guests", display_name="Guests  of the\nlibrary", token_budget=0),
        Group(name="two words", display_name="Two", token_budget=0),
    ])
    await db.commit()
    code, out, err = await groups()
    assert (code, err) == (0, "")
    assert out.splitlines() == [
        "decided_by=mindrouter", "trial=no", "rules=0", "entra_people=0",
        "group=other Other", "group=students Students", "group=staff Staff", "group=faculty Faculty", "group=vip Vip",
        "group=guests Guests of the library",
    ]


async def test_it_shows_what_is_set_and_whether_people_use_entra(db, groups, entra_ready):  # noqa: F811
    await sign_in(db)
    await switch(db, "mindrouter", trial=True)
    assert (await groups())[1].splitlines()[:4] == ["decided_by=mindrouter", "trial=yes", "rules=2", "entra_people=1"]


# --- saving ----------------------------------------------------------------------------


async def test_a_new_install_sets_choice_and_rules(db, groups, entra_ready):  # noqa: F811
    assert await groups("--decided-by", "both", "--rule", VIP, "--rule", FACULTY) == (0, "saved\n", "")
    assert await stored(db) == ("both", False, [VIP, FACULTY])
    row = (await db.execute(select(AdminAuditLog))).scalar_one()
    assert (row.action, row.user_id) == ("group_assignment.update", None)
    assert "backend.app.bootstrap groups" in row.detail and row.after_value["decided_by"] == "both"

    # An interrupted install does it again, perhaps with the ID typed another way.
    typed = f" {{{VIP_ID.upper()}}} = VIP"
    assert await groups("--decided-by", "both", "--rule", typed, "--rule", FACULTY) == (0, "unchanged\n", "")
    assert (await service.load(db)).revision == 1
    assert len((await db.execute(select(AdminAuditLog))).all()) == 1


@pytest.mark.parametrize("given", [
    [FACULTY],
    [FACULTY, VIP],
    [VIP, f"{FACULTY_ID}=staff"],
    [VIP, FACULTY, f"{FACULTY_ID[:-1]}9=staff"],
])
@pytest.mark.parametrize("choice", [[], ["--decided-by", "entra"]])
async def test_other_rules_that_are_there_already_stay(
    db, groups, entra_ready, monkeypatch, given, choice  # noqa: F811
):
    monkeypatch.setattr(get_settings(), "app_base_url", "https://mindrouter.test-site.org/")
    await switch(db, "both")
    code, out, err = await groups(*choice, *(x for rule in given for x in ("--rule", rule)))
    assert (code, out) == (3, "")
    assert err == ("Not saved: there are 2 rules already, so nothing was changed. Change rules here: "
                   "https://mindrouter.test-site.org/admin/group-rules\n")
    assert await stored(db) == ("both", False, [VIP, FACULTY])


async def test_a_role_rule_is_another_rule(db, groups, entra_ready):  # noqa: F811
    await switch(db, "both", rules=[STAFF_ROLE])
    code, _, err = await groups("--rule", FACULTY)
    assert code == 3 and "there is 1 rule already" in err


async def test_the_same_rules_can_be_switched_on_and_keep_their_names(db, groups, entra_ready):  # noqa: F811
    await switch(db, "mindrouter", trial=True)
    assert (await groups("--rule", VIP, "--rule", FACULTY))[:2] == (0, "unchanged\n")
    assert (await groups("--decided-by", "entra", "--rule", VIP, "--rule", FACULTY))[:2] == (0, "saved\n")
    a = await service.load(db)
    assert (a.decided_by, a.trial, [r.label for r in a.rules]) == ("entra", False, ["VIP", "AI Faculty"])


async def test_the_choice_alone_leaves_the_rules(db, groups, entra_ready):  # noqa: F811
    await switch(db, "both")
    assert (await groups("--decided-by", "mindrouter"))[:2] == (0, "saved\n")
    assert (await groups("--decided-by", "mindrouter"))[:2] == (0, "unchanged\n")
    assert await stored(db) == ("mindrouter", False, [VIP, FACULTY])


async def test_a_trial_moves_nobody(db, groups, entra_ready):  # noqa: F811
    user = await sign_in(db, title=None)
    assert (await groups("--trial", "--rule", FACULTY))[:2] == (0, "saved\n")
    assert await stored(db) == ("mindrouter", True, [FACULTY])
    assert (await groups("--decided-by", "mindrouter", "--trial", "--rule", FACULTY))[:2] == (0, "unchanged\n")
    user = await sign_in(db, {ga.Rule("group", FACULTY_ID, "faculty").key}, title=None)
    assert user.group.name == "other" and user.directory_matches


# --- refused ---------------------------------------------------------------------------


@pytest.mark.parametrize("options, reason", [
    (["--decided-by", "both"], "Add at least one rule first"),
    (["--decided-by", "entra"], "Add at least one rule first"),
    (["--trial"], "Add at least one rule first"),
    (["--decided-by", "both", "--trial", "--rule", FACULTY], "only while MindRouter decides"),
    (["--rule", "AI Faculty=faculty"], "Rule 1: this is not an object ID"),
    (["--rule", VIP, "--rule", FACULTY_ID], "Rule 2: write it as OBJECT-ID=GROUP"),
    (["--rule", f"{FACULTY_ID}=professors"], "there is no MindRouter group 'professors'"),
    (["--rule", f"{FACULTY_ID}="], "there is no MindRouter group ''"),
    (["--rule", f"{FACULTY_ID}=admin"], "cannot fill an administrator or auditor group"),
    (["--rule", FACULTY, "--rule", f"{FACULTY_ID.upper()}=staff"], "Rule 2: there is already a rule for this"),
])
async def test_refused_with_the_reason(db, groups, entra_ready, options, reason):  # noqa: F811
    code, out, err = await groups(*options)
    assert (code, out) == (2, "") and err.startswith("Not saved: ") and reason in err
    assert await stored(db) == NOTHING


@pytest.mark.parametrize("enabled, tenant, reason", [
    (False, None, "Sign-in with Microsoft Entra is not set up"),
    (True, "common", "lets people of other organisations sign in"),
])
@pytest.mark.parametrize("choice", ["both", "entra"])
async def test_rules_cannot_decide_without_an_entra_of_our_own(
    db, groups, monkeypatch, enabled, tenant, reason, choice  # noqa: F811
):
    monkeypatch.setattr(service, "current_entra_problem", lambda: ga.entra_problem(enabled, tenant))
    code, out, err = await groups("--decided-by", choice, "--rule", FACULTY)
    assert (code, out) == (2, "") and reason in err
    assert await stored(db) == NOTHING


async def test_an_unknown_choice_is_a_usage_error(groups):
    with pytest.raises(SystemExit) as stop:
        await groups("--decided-by", "everybody")
    assert stop.value.code == 2


# --- failed ----------------------------------------------------------------------------


@pytest.mark.parametrize("state, code", [("behind", 4), ("missing", 4), ("ahead", 4), ("unknown", 1)])
@pytest.mark.parametrize("options, prefix", [
    ([], "Not read: "), (["--decided-by", "both", "--rule", FACULTY], "Not saved: ")])
async def test_it_needs_a_current_schema(db, groups, entra_ready, schema, state, code, options, prefix):  # noqa: F811
    schema.state = state
    got, out, err = await groups(*options)
    assert (got, out) == (code, "") and err.startswith(prefix)
    assert await stored(db) == NOTHING


async def test_a_change_by_somebody_else_at_the_same_moment_is_kept(db, groups, entra_ready, monkeypatch):  # noqa: F811
    """Rules that were saved after the command looked are not replaced either."""
    save = service.save

    async def after_somebody_else(session_, new, **kw):
        await save(session_, {"decided_by": "entra", "rules": [VIP_RULE]}, actor_id=None)
        await session_.commit()
        return await save(session_, new, **kw)

    monkeypatch.setattr(service, "save", after_somebody_else)
    code, out, err = await groups("--decided-by", "both", "--rule", FACULTY)
    assert (code, out) == (1, "") and "Somebody else changed this" in err
    assert await stored(db) == ("entra", False, [VIP])


async def test_an_unexpected_error_saves_nothing_and_is_named(db, groups, entra_ready, monkeypatch):  # noqa: F811
    monkeypatch.setattr(service.crud, "log_admin_action", AsyncMock(side_effect=RuntimeError("the details")))
    assert await groups("--decided-by", "both", "--rule", FACULTY) == (1, "", "Not saved: unexpected RuntimeError.\n")
    assert await stored(db) == NOTHING


async def test_a_damaged_setting_does_not_spoil_the_lines(db, groups):  # noqa: F811
    """It is reported in the log, which must not get between the lines on stdout."""
    await service.crud.set_config(db, ga.CONFIG_KEY, {"decided_by": "everyone"})
    await db.commit()
    code, out, _ = await groups()
    assert code == 0 and all("=" in line.split(" ")[0] for line in out.splitlines())
    assert out.startswith("decided_by=mindrouter\n")


# --- the groups of a new database --------------------------------------------------------


def groups_after_the_migrations():
    """The rows that migrations 009 and 041 insert. The whole chain needs
    MariaDB, so only what they say about groups is carried out here."""
    database = sqlite3.connect(":memory:")
    database.row_factory = sqlite3.Row
    database.execute(
        "CREATE TABLE groups (id INTEGER PRIMARY KEY, name, display_name, description, token_budget, rpm_limit,"
        " max_concurrent, scheduler_weight, is_admin, is_auditor DEFAULT 0, api_key_expiry_days, max_api_keys)")
    for pattern in ("*_009_*.py", "*_041_*.py"):
        (path,) = MIGRATIONS.glob(pattern)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        migration = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(migration)
        migration.op = MagicMock()
        migration.upgrade()
        for call in migration.op.bulk_insert.call_args_list:
            for row in call.args[1]:
                columns, values = ", ".join(row), ", ".join("?" * len(row))
                database.execute(f"INSERT INTO groups ({columns}) VALUES ({values})", list(row.values()))
        for call in migration.op.execute.call_args_list:
            if "INSERT INTO groups" in call.args[0]:
                database.execute(call.args[0])
    return [dict(row) for row in database.execute("SELECT * FROM groups ORDER BY id")]


async def test_the_groups_of_a_new_database_are_those_the_installer_offers(db, groups):  # noqa: F811
    rows = groups_after_the_migrations()
    assert [r["name"] for r in rows if r["is_admin"] or r["is_auditor"]] == ["admin", "auditor"]
    await db.execute(delete(Group))
    db.add_all([Group(id=r["id"], name=r["name"], display_name=r["display_name"], token_budget=0,
                      is_admin=bool(r["is_admin"]), is_auditor=bool(r["is_auditor"])) for r in rows])
    await db.commit()
    offered = [line.partition("=")[2] for line in (await groups())[1].splitlines() if line.startswith("group=")]
    assert offered == FRESH_GROUPS


def test_no_other_migration_adds_or_renames_a_group():
    """Otherwise the list above has to be made from that one, too."""
    makers = [p.name.split("_")[2] for p in sorted(MIGRATIONS.glob("*.py"))
              if "INSERT INTO groups" in p.read_text().replace("`", "")
              or "bulk_insert(groups" in p.read_text() or "UPDATE groups SET name" in p.read_text()]
    assert makers == ["009", "041"]
