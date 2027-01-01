############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_group_assignment_admin.py: The admin page and API for who decides
#     a person's group
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""The admin page, the user page and the admin API for core/group_assignment.py,
called over HTTP with the real routes and templates."""

import html
import re
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select
from starlette.middleware.sessions import SessionMiddleware

from backend.app.api import admin_api
from backend.app.api.auth import authenticate_credential
from backend.app.dashboard import group_assignment_routes, routes
from backend.app.db import crud
from backend.app.db.models import AdminAuditLog, Group, User
from backend.app.db.session import get_async_db
from backend.app.services import group_assignment as service
from backend.app.tests.unit.test_group_assignment import (  # noqa: F401
    FACULTY_ID,
    FACULTY_KEY,
    FACULTY_RULE,
    OID,
    VIP_KEY,
    VIP_RULE,
    db,
    entra_ready,
    sign_in,
    switch,
)

API = "/api/admin/group-assignment"
PAGE = "/admin/group-rules"


@pytest.fixture
async def world(db, entra_ready, monkeypatch):  # noqa: F811
    """An administrator, an auditor and the app; `w.who` is who is signed in."""
    auditors = Group(name="auditors", display_name="Auditors", token_budget=0, is_auditor=True)
    db.add(auditors)
    await db.flush()
    admin_group = await crud.get_group_by_name(db, "admin")
    people = {}
    for name, group in (("root", admin_group), ("reader", auditors)):
        person = await crud.create_user(
            db, username=name, email=f"{name}@example.edu", password_hash="x", group_id=group.id)
        people[name] = NS(id=person.id)
    await db.commit()
    w = NS(db=db, who=people["root"], **people)

    app = FastAPI()
    app.add_middleware(SessionMiddleware, secret_key="test")
    app.include_router(group_assignment_routes.group_rules_router)
    app.include_router(routes.dashboard_router)
    app.include_router(admin_api.router, prefix="/api/admin")

    async def credential():
        return await crud.get_user_by_id(db, w.who.id), NS(id=1, scopes=None)

    app.dependency_overrides[get_async_db] = lambda: db
    app.dependency_overrides[authenticate_credential] = credential
    for module in (routes, group_assignment_routes):
        monkeypatch.setattr(module, "get_session_user_id", lambda request: w.who and w.who.id)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        w.client = client
        yield w


def said(response):
    """What a redirect tells the administrator: ("success" or "error", text)."""
    assert response.status_code == 302, response.text
    (kind, (text,)), = parse_qs(urlsplit(response.headers["location"]).query).items()
    return kind, text


async def revision(w):
    return (await service.load(w.db)).revision


async def group_id(w, name):
    return (await crud.get_group_by_name(w.db, name)).id


def text_of(page):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", page)))


# --- the admin API -------------------------------------------------------------------


async def test_the_api_reads_and_changes_the_whole_setting(world):
    w = world
    start = (await w.client.get(API)).json()
    assert (start["decided_by"], start["trial"], start["rules"], start["revision"]) == ("mindrouter", False, [], 0)
    assert start["entra_available"] is True and start["last_lookup_failure"] is None

    saved = await w.client.put(API, json={"decided_by": "both", "rules": [VIP_RULE, FACULTY_RULE], "revision": 0})
    assert saved.status_code == 200, saved.text
    assert [(r["group"], r["people"]) for r in saved.json()["rules"]] == [("vip", 0), ("faculty", 0)]
    assert (await w.client.get(API)).json() == saved.json()

    # What is left out stays.
    answer = (await w.client.put(API, json={"decided_by": "entra"})).json()
    assert answer["decided_by"] == "entra" and len(answer["rules"]) == 2

    # What was read can be sent back as it is.
    again = await w.client.put(API, json=answer)
    assert again.status_code == 200 and again.json()["rules"] == answer["rules"]


@pytest.mark.parametrize("body, status, message", [
    ({}, 400, "No fields"),
    ({"revision": 1}, 400, "No fields"),
    ({"decided_by": "nobody"}, 400, ""),
    ({"rules": [dict(FACULTY_RULE, group="admin")]}, 400, "administrator"),
    ({"rules": [dict(FACULTY_RULE, value="AI Faculty")]}, 400, "ID"),
    ({"rules": []}, 400, "rule"),
    ({"decided_by": "both", "revision": 7}, 409, "Somebody else"),
    ({"rules": [{"value": FACULTY_ID}]}, 422, ""),
])
async def test_what_the_api_refuses(world, body, status, message):
    w = world
    await switch(w.db, "entra")
    before = (await service.load(w.db)).as_dict()
    answer = await w.client.put(API, json=body)
    assert answer.status_code == status, answer.text
    assert message in str(answer.json()["detail"])
    assert (await service.load(w.db)).as_dict() == before


async def test_an_auditor_may_read_but_not_change(world):
    w = world
    w.who = w.reader
    assert (await w.client.get(API)).status_code == 200
    assert (await w.client.get(f"{API}/preview")).status_code == 200
    assert (await w.client.put(API, json={"trial": True})).status_code == 403


async def test_the_api_preview_lists_who_would_move(world):
    w = world
    await sign_in(w.db, title=None)
    await switch(w.db, "mindrouter", trial=True)
    user = await sign_in(w.db, {FACULTY_KEY})
    counts = (await w.client.get(f"{API}/preview")).json()
    assert counts == {"choices": {
        "mindrouter": {"stay": 1, "move": 0, "unknown": 0},
        "both": {"stay": 0, "move": 1, "unknown": 0},
        "entra": {"stay": 0, "move": 1, "unknown": 0},
    }}
    moves = (await w.client.get(f"{API}/preview?decided_by=both")).json()["moves"]
    assert moves["total"] == 1 and moves["users"] == [
        {"id": user.id, "username": user.username, "group_now": "other", "group_then": "faculty", "reason": "rule"}]
    assert (await w.client.get(f"{API}/preview?decided_by=both&skip=1")).json()["moves"]["users"] == []
    assert (await w.client.get(f"{API}/preview?decided_by=x")).status_code == 400


async def test_choosing_and_releasing_a_group_through_the_api(world):
    w = world
    await switch(w.db, "both")
    user = await sign_in(w.db, {FACULTY_KEY})
    url = f"/api/admin/users/{user.id}"

    # The group they are in: still a choice, since it was sent.
    assert (await w.client.patch(url, json={"group_id": user.group_id})).status_code == 200
    assert (await sign_in(w.db, {VIP_KEY})).group.name == "faculty"
    listed = (await w.client.get("/api/admin/users?search=p@example.edu")).json()["users"][0]
    assert (listed["group_set_by"], listed["pinned_group_id"]) == ("admin", user.group_id)

    # Read, one field changed, and everything sent back: no choice was made.
    for pinned in (user.group_id, None):
        user.pinned_group_id = pinned
        await w.db.commit()
        read = (await w.client.get("/api/admin/users?search=p@example.edu")).json()["users"][0]
        assert (await w.client.patch(url, json={**read, "full_name": "Changed"})).status_code == 200
        await w.db.refresh(user)
        assert (user.pinned_group_id, user.full_name) == (pinned, "Changed")
    # The same with another group: that is one.
    staff = await group_id(w, "staff")
    assert (await w.client.patch(url, json={**read, "group_id": staff})).status_code == 200
    await w.db.refresh(user)
    assert user.pinned_group_id == user.group_id == staff

    # Read, then decided anew, then everything sent back: that undoes nothing.
    # After the upgrade nobody has a time yet (None), and the group an
    # administrator chose in between can be the one the person was in.
    for set_at in (user.group_set_at, None):
        for chosen in ("vip", "staff"):
            user.group_id, user.pinned_group_id = staff, None
            user.group_set_by, user.group_set_at = None, set_at
            await w.db.commit()
            read = (await w.client.get("/api/admin/users?search=p@example.edu")).json()["users"][0]
            service.choose(user, await group_id(w, chosen))
            await w.db.commit()
            stale = await w.client.patch(url, json={**read, "full_name": "Stale"})
            assert stale.status_code == 409 and "changed since you read it" in stale.json()["detail"], (set_at, chosen)
            await w.db.refresh(user)
            assert user.pinned_group_id == user.group_id == await group_id(w, chosen) and user.full_name == "Changed"
    # A fresh copy with another group is a choice, with or without a time.
    user.group_set_at = None
    await w.db.commit()
    read = (await w.client.get("/api/admin/users?search=p@example.edu")).json()["users"][0]
    assert (await w.client.patch(url, json={**read, "group_id": await group_id(w, "vip")})).status_code == 200

    assert (await w.client.patch(url, json={"pinned_group_id": 3})).status_code == 400
    assert (await w.client.patch(url, json={"pinned_group_id": None, "group_id": 3})).status_code == 400
    assert (await w.client.patch(url, json={"pinned_group_id": None})).status_code == 200
    assert (await sign_in(w.db, {VIP_KEY})).group.name == "vip"

    # Something else about the person is no choice of a group.
    assert (await w.client.patch(url, json={"college": "Law"})).status_code == 200
    await w.db.refresh(user)
    assert user.pinned_group_id is None and user.college == "Law"


async def test_with_entra_only_the_api_still_makes_administrators(world):
    w = world
    await switch(w.db, "entra")
    user = await sign_in(w.db, {FACULTY_KEY})
    url = f"/api/admin/users/{user.id}"
    refused = await w.client.patch(url, json={"group_id": await group_id(w, "vip"), "college": "Law"})
    assert refused.status_code == 409 and "Entra decides" in refused.json()["detail"]
    await w.db.refresh(user)
    assert user.college is None, "nothing of a refused request is kept"
    assert (await w.client.patch(url, json={"group_id": await group_id(w, "admin")})).status_code == 200
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "admin"
    assert (await w.client.patch(url, json={"pinned_group_id": None})).status_code == 200
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "faculty"
    # An account that does not sign in with Entra is not under the rules.
    local = await w.client.patch(f"/api/admin/users/{w.reader.id}", json={"group_id": await group_id(w, "vip")})
    assert local.status_code == 200


async def test_an_account_made_through_the_api_keeps_its_group(world):
    w = world
    made = await w.client.post("/api/admin/users", json={
        "username": "new", "email": "p@example.edu", "password": "long enough", "group_id": await group_id(w, "staff")})
    assert made.status_code == 200, made.text
    user = await crud.get_user_by_id(w.db, made.json()["id"])
    assert (user.group_set_by, user.pinned_group_id) == ("admin", user.group_id)


async def test_groups_in_the_api_show_and_protect_their_rules(world):
    w = world
    await switch(w.db, "both")
    counts = {g["name"]: g["entra_rule_count"] for g in (await w.client.get("/api/admin/groups")).json()["groups"]}
    assert counts["vip"] == counts["faculty"] == 1 and counts["staff"] == 0
    url = f"/api/admin/groups/{await group_id(w, 'vip')}"
    for answer in (await w.client.delete(url), await w.client.patch(url, json={"is_admin": True})):
        assert answer.status_code == 409 and "rule" in answer.json()["detail"]


# --- the page ------------------------------------------------------------------------


async def test_the_page_from_the_first_rule_to_the_switch(world):
    w = world
    page = (await w.client.get(PAGE)).text
    assert "Add a rule below before Entra can decide" in page
    assert page.count('type="radio"') == 3 and len(re.findall(r'value="(?:both|entra)"[^>]*?disabled', page)) == 2
    assert "What each choice would do" not in page

    add = {"revision": 0, "kind": "group", "value": FACULTY_ID.upper(), "label": "<b>AI</b>", "group": "faculty"}
    assert said(await w.client.post(f"{PAGE}/add", data=add))[0] == "success"
    assert "Somebody else" in said(await w.client.post(f"{PAGE}/add", data=add))[1]
    assert said(await w.client.post(f"{PAGE}/add", data={**add, "revision": 1}))[0] == "error", "the same group twice"
    role = {"revision": 1, "kind": "role", "value": "ai.vip", "group": "vip"}
    assert said(await w.client.post(f"{PAGE}/add", data=role))[0] == "success"

    await sign_in(w.db, title=None)
    assert said(await w.client.post(f"{PAGE}/choice", data={"decided_by": "mindrouter", "trial": "on", "revision": 2}))[0] == "success"
    await sign_in(w.db, {FACULTY_KEY})
    page = (await w.client.get(f"{PAGE}?show=both")).text
    assert "<b>AI</b>" not in page and "&lt;b&gt;AI" in page
    assert len(re.findall(r'value="(?:both|entra)"[^>]*?disabled', page)) == 0
    assert "Of 1 people checked, 1 move" in page
    assert "Entra rules, with exceptions: 1 person moves at the next sign-in" in text_of(page)

    assert said(await w.client.post(f"{PAGE}/choice", data={"decided_by": "both", "revision": 3}))[0] == "success"
    setting = await service.load(w.db)
    assert (setting.mode, setting.trial) == ("both", False)
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "faculty"


async def test_order_edit_and_delete(world):
    w = world
    await switch(w.db, "both")

    async def change(key, action, **more):
        data = {"revision": await revision(w), "key": key, "action": action, **more}
        return said(await w.client.post(f"{PAGE}/change", data=data))

    async def rules():
        return [(r.key, r.group, r.label) for r in (await service.load(w.db)).rules]

    assert (await change(FACULTY_KEY, "up"))[0] == "success"
    assert [k for k, _, _ in await rules()] == [FACULTY_KEY, VIP_KEY]
    assert (await change(FACULTY_KEY, "up"))[0] == "error"
    assert (await change(FACULTY_KEY, "down"))[0] == "success"
    assert (await change(FACULTY_KEY, "edit", group="staff", label="Lab"))[0] == "success"
    assert (await rules())[1] == (FACULTY_KEY, "staff", "Lab")
    assert (await change(FACULTY_KEY, "edit", group="admin", label=""))[0] == "error"
    assert (await change("group:x", "delete"))[0] == "error"
    assert (await change(FACULTY_KEY, "explode"))[0] == "error"
    assert (await change(FACULTY_KEY, "delete"))[0] == "success"
    assert (await change(VIP_KEY, "delete"))[0] == "error", "the last rule, while Entra decides"
    assert [k for k, _, _ in await rules()] == [VIP_KEY]


async def test_who_may_see_and_use_the_page(world):
    w = world
    await switch(w.db, "both")
    before = (await service.load(w.db)).as_dict()
    w.who = w.reader
    page = (await w.client.get(PAGE)).text
    assert "<fieldset disabled>" in page and "Add a rule</h3>" not in page and "/admin/group-rules/change" not in page
    user = await sign_in(w.db, {FACULTY_KEY})
    for who in (w.reader, user, None):
        w.who = who
        for path in ("choice", "add", "change"):
            data = {"decided_by": "entra", "revision": 1, "kind": "role", "value": "x", "group": "vip",
                    "key": VIP_KEY, "action": "delete"}
            answer = await w.client.post(f"{PAGE}/{path}", data=data)
            assert answer.status_code == 302 and answer.headers["location"] in ("/dashboard", "/login")
        if who is not w.reader:
            assert (await w.client.get(PAGE)).status_code == 302
    assert (await service.load(w.db)).as_dict() == before


async def test_the_page_says_what_is_wrong(world, monkeypatch):
    w = world
    await switch(w.db, "both")
    other = await crud.get_group_by_name(w.db, "other")
    other.name = "renamed"
    await crud.set_config(w.db, service.STATUS_KEY, {
        "count": 3, "since": "2026-01-02T03:04:05+00:00", "last": "2026-01-02T03:04:05+00:00", "reason": "Entra said no."})
    await w.db.commit()
    monkeypatch.setattr(service, "current_entra_problem", lambda: "Entra sign-in is not set up.")
    page = text_of((await w.client.get(PAGE)).text)
    assert "The default group other does not exist" in page
    assert "did not fully answer at the last 3 sign-ins" in page and "Entra said no." in page
    assert "Entra is not asked, so nobody is moved. Entra sign-in is not set up." in page
    assert "You can prepare rules now" not in page
    await switch(w.db, "mindrouter")
    page = (await w.client.get(PAGE)).text
    assert "You can prepare rules now, but not try them" in page
    assert re.search(r'<input[^>]*id="trial"[^>]*disabled', page)


async def test_the_page_warns_about_a_default_group_with_rights(world):
    w = world
    await switch(w.db, "both")
    (await crud.get_group_by_name(w.db, "other")).is_auditor = True
    await w.db.commit()
    assert "New people who would be put into it cannot sign in" in text_of((await w.client.get(PAGE)).text)


async def test_the_page_says_what_an_unusable_rule_does(world):
    w = world
    await switch(w.db, "both")
    (await crud.get_group_by_name(w.db, "vip")).is_auditor = True
    await w.db.commit()
    assert "not moved, not even by a rule below" in text_of((await w.client.get(PAGE)).text)
    assert (await sign_in(w.db, {VIP_KEY, FACULTY_KEY}, title=None)).group.name == "other"
    await sign_in(w.db, {FACULTY_KEY})
    assert (await sign_in(w.db, {VIP_KEY, FACULTY_KEY})).group.name == "faculty"


async def test_the_groups_page_says_how_a_group_is_emptied(world):
    w = world
    await switch(w.db, "entra")
    user = await sign_in(w.db, set())
    assert user.group.name == "other"
    service.mark(user, await group_id(w, "staff"), "rule")
    await sign_in(w.db, set(), id="aaaaaaaa-0000-0000-0000-000000000002", mail="q@example.edu")
    service.mark(user, await group_id(w, "staff"), "rule")
    await w.db.commit()
    page = (await w.client.get("/admin/groups")).text
    assert page.count("everybody who fits no Entra rule is put into it") == 1
    assert page.count("leave it at their next sign-in") == 1, "staff"
    assert page.count("reassign each member to another group first") == 2, "administrators and auditors"


async def test_every_field_and_button_of_the_page_has_a_name(world):
    """A screen reader reads the label, not the icon."""
    w = world
    await switch(w.db, "mindrouter")
    page = (await w.client.get(PAGE)).text
    page = page[page.index("Who decides a person's group</h1>"):]
    labels = set(re.findall(r'<label[^>]*for="([^"]+)"', page))
    for field in re.findall(r"<(?:input|select)\b[^>]*>", page):
        if 'type="hidden"' not in field:
            assert re.search(r'id="([^"]+)"', field).group(1) in labels, field
    for button, inside in re.findall(r"(<button\b[^>]*>)(.*?)</button>", page, re.S):
        assert "aria-label" in button or text_of(inside).strip(), button
    ids = re.findall(r'\bid="([^"]+)"', page)
    assert len(ids) == len(set(ids))
    assert set(re.findall(r'aria-describedby="([^"]+)"', page)) <= set(ids)


async def test_the_groups_page_names_the_setting_and_keeps_groups_with_rules(world):
    w = world
    page = (await w.client.get("/admin/groups")).text
    assert "Who decides a person's group: MindRouter" in text_of(page) and "1 rule" not in text_of(page)
    await switch(w.db, "both")
    page = (await w.client.get("/admin/groups")).text
    assert "Entra rules, with exceptions" in page and "delete those rules first" in page
    vip = await group_id(w, "vip")
    assert f'action="/admin/groups/{vip}/delete"' not in page
    assert f'action="/admin/groups/{await group_id(w, "staff")}/delete"' in page
    assert "Cannot delete this group" in said(await w.client.post(f"/admin/groups/{vip}/delete"))[1]
    assert "Entra rules fill this group" in said(
        await w.client.post(f"/admin/groups/{vip}/edit", data={"display_name": "V", "is_admin": "on"}))[1]


# --- the user page -------------------------------------------------------------------


async def user_page(w, monkeypatch, user):
    """The page, and what its group field would send if nothing is touched."""
    async def stats(db, user_id):  # noqa: F811
        person = await crud.get_user_by_id(db, user_id)
        return {"user": person, "quota": None, "api_keys": [], "total_tokens": 0, "prompt_tokens": 0,
                "completion_tokens": 0, "request_count": 0, "favorite_models": [], "api_key_count": 0}

    monkeypatch.setattr(crud, "get_user_with_stats", stats)
    for name in ("get_user_monthly_usage", "get_user_recent_ips"):
        monkeypatch.setattr(crud, name, AsyncMock(return_value=[]))
    page = (await w.client.get(f"/admin/users/{user.id}")).text
    select_field = re.search(r'<select[^>]*id="group_id".*?</select>', page, re.S).group(0)
    options = dict((v, " ".join(t.split())) for v, t in re.findall(r'<option value="(\w+)"[^>]*>(.*?)</option>', select_field, re.S))
    (chosen,) = re.findall(r'<option value="(\w+)" selected', select_field)
    shown = re.search(r'name="group_was" value="(\w+)"', page).group(1)
    assert shown == chosen, "what the page remembers is what it shows"
    return page, options, {"group_id": chosen, "group_was": shown, "full_name": "New Name"}


@pytest.mark.parametrize("mode", ["mindrouter", "both", "entra"])
@pytest.mark.parametrize("pinned", [None, "vip", "admin"])
async def test_saving_a_name_never_touches_the_group(world, monkeypatch, mode, pinned):
    w = world
    await switch(w.db, mode)
    user = await sign_in(w.db, {FACULTY_KEY})
    if pinned:
        service.choose(user, await group_id(w, pinned))
        await w.db.commit()
        user = await sign_in(w.db, {FACULTY_KEY})
    before = (user.group_id, user.pinned_group_id, user.group_set_by)
    _, _, form = await user_page(w, monkeypatch, user)
    assert said(await w.client.post(f"/admin/users/{user.id}/edit", data=form)) == ("success", "updated")
    await w.db.refresh(user)
    assert (user.group_id, user.pinned_group_id, user.group_set_by) == before
    assert user.full_name == "New Name"


async def test_the_choices_on_the_user_page(world, monkeypatch):
    w = world
    await switch(w.db, "both")
    user = await sign_in(w.db, {FACULTY_KEY})
    vip, staff, admin = [str(await group_id(w, n)) for n in ("vip", "staff", "admin")]
    url = f"/admin/users/{user.id}/edit"

    page, options, form = await user_page(w, monkeypatch, user)
    assert options["rules"] == "Let the rules decide (now: Faculty)" and options[vip] == "Always: Vip"
    assert "Set by an Entra rule" in page and "AI Faculty &rarr; Faculty" in page

    await w.client.post(url, data={**form, "group_id": vip})
    page, _, form = await user_page(w, monkeypatch, user)
    assert form["group_id"] == vip and "Chosen by an administrator" in page
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "vip"

    # Only Entra decides: the choice is kept, does not count, and is not offered.
    await switch(w.db, "entra")
    user = await sign_in(w.db, {FACULTY_KEY})
    page, options, form = await user_page(w, monkeypatch, user)
    assert options["rules"] == "Entra decides (now: Faculty)" and admin in options and staff not in options
    assert "An administrator chose Vip earlier" in page and "does not count" in page
    assert "Entra decides" in said(await w.client.post(url, data={**form, "group_id": staff}))[1]

    # And it comes back.
    await switch(w.db, "both")
    page, options, form = await user_page(w, monkeypatch, user)
    assert options[form["group_id"]] == "Faculty now, Vip from the next sign-in"
    assert "comes back at the next sign-in" in page and "The first one counts" not in page
    await w.client.post(url, data={**form, "group_id": "rules"})
    page, _, _ = await user_page(w, monkeypatch, user)
    assert "The first one counts" in page
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "faculty"


@pytest.mark.parametrize("mode", ["mindrouter", "both"])
@pytest.mark.parametrize("pick, at_once, later", [("faculty", "faculty", "faculty"), ("vip", "vip", "vip"), (None, "faculty", "vip")])
async def test_when_an_earlier_choice_is_about_to_come_back(world, monkeypatch, mode, pick, at_once, later):
    """Keep the present group, go back at once, or leave it to the next sign-in."""
    w = world
    user = await sign_in(w.db)
    service.choose(user, await group_id(w, "vip"))
    await w.db.commit()
    await switch(w.db, "entra", rules=[FACULTY_RULE])
    await sign_in(w.db, {FACULTY_KEY})
    await switch(w.db, mode, rules=[FACULTY_RULE])
    _, _, form = await user_page(w, monkeypatch, user)
    if pick:
        form["group_id"] = str(await group_id(w, pick))
    await w.client.post(f"/admin/users/{user.id}/edit", data=form)
    await w.db.refresh(user, ["group_id", "group"])
    assert user.group.name == at_once
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == later


@pytest.mark.parametrize("mode", ["both", "entra"])
async def test_no_promise_while_entra_cannot_be_asked(world, monkeypatch, mode):
    """A sign-in moves nobody then, so an earlier choice does not come back."""
    w = world
    user = await sign_in(w.db)
    service.choose(user, await group_id(w, "vip"))
    await w.db.commit()
    await switch(w.db, "entra", rules=[FACULTY_RULE])
    await sign_in(w.db, {FACULTY_KEY})
    await switch(w.db, mode, rules=[FACULTY_RULE])
    monkeypatch.setattr(service, "current_entra_problem", lambda: "Not your own tenant.")
    page, options, form = await user_page(w, monkeypatch, user)
    assert options[form["group_id"]] == "Faculty (chosen earlier: Vip)"
    assert "Nobody is moved while Entra cannot be asked" in page and "next sign-in" not in page
    assert (await sign_in(w.db)).group.name == "faculty"


async def test_an_earlier_choice_can_be_dropped_while_only_entra_decides(world, monkeypatch):
    w = world
    user = await sign_in(w.db)
    service.choose(user, await group_id(w, "vip"))
    await w.db.commit()
    await switch(w.db, "entra", rules=[FACULTY_RULE])
    await sign_in(w.db, {FACULTY_KEY})
    _, options, form = await user_page(w, monkeypatch, user)
    assert options["forget"] == "Entra decides; forget the earlier choice of Vip"
    await w.client.post(f"/admin/users/{user.id}/edit", data={**form, "group_id": "forget"})
    await w.db.refresh(user)
    assert user.pinned_group_id is None and user.group_id == await group_id(w, "faculty")


async def test_people_can_be_moved_by_hand_while_entra_cannot_be_asked(world, monkeypatch):
    w = world
    await switch(w.db, "entra")
    user = await sign_in(w.db, {FACULTY_KEY})
    monkeypatch.setattr(service, "current_entra_problem", lambda: "Entra sign-in is not set up.")
    _, options, form = await user_page(w, monkeypatch, user)
    staff = str(await group_id(w, "staff"))
    assert form["group_id"] == str(user.group_id) and options[staff] == "Staff"
    assert said(await w.client.post(f"/admin/users/{user.id}/edit", data={**form, "group_id": staff})) == ("success", "updated")
    assert (await w.client.patch(f"/api/admin/users/{user.id}", json={"group_id": await group_id(w, "vip")})).status_code == 200


async def test_saving_the_page_settles_an_account_an_app_created(world, monkeypatch):
    """As before this setting existed: the group shown is then kept."""
    w = world
    user = await sign_in(w.db, direct=False, title=None)
    user.group_classified = False
    await w.db.commit()
    _, _, form = await user_page(w, monkeypatch, user)
    await w.client.post(f"/admin/users/{user.id}/edit", data=form)
    user = await sign_in(w.db)
    assert user.group.name == "other" and user.pinned_group_id is None


async def test_a_wrong_number_changes_nothing(world, monkeypatch):
    w = world
    user = await sign_in(w.db)
    _, _, form = await user_page(w, monkeypatch, user)
    form.update(group_id=str(await group_id(w, "admin")), weight_override="x")
    assert said(await w.client.post(f"/admin/users/{user.id}/edit", data=form))[0] == "error"
    await w.db.refresh(user)
    assert user.group_id == await group_id(w, "faculty")


async def test_an_administrator_is_made_and_unmade_on_the_user_page(world, monkeypatch):
    w = world
    await switch(w.db, "entra")
    user = await sign_in(w.db, {FACULTY_KEY})
    admin, url = str(await group_id(w, "admin")), f"/admin/users/{user.id}/edit"
    _, _, form = await user_page(w, monkeypatch, user)
    await w.client.post(url, data={**form, "group_id": admin})
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "admin"
    _, _, form = await user_page(w, monkeypatch, user)
    assert form["group_id"] == admin
    await w.client.post(url, data={**form, "group_id": "rules"})
    await w.db.refresh(user, ["group_id", "group"])
    assert user.group.name == "other", "the rights end now, not at the next sign-in"
    assert (await sign_in(w.db, {FACULTY_KEY})).group.name == "faculty"


@pytest.mark.parametrize("bad", ["999", "x", "-1", ""])
async def test_a_group_that_does_not_exist_changes_nothing(world, monkeypatch, bad):
    w = world
    user = await sign_in(w.db)
    _, _, form = await user_page(w, monkeypatch, user)
    answer = await w.client.post(f"/admin/users/{user.id}/edit", data={**form, "group_id": bad})
    assert answer.status_code in (302, 422) and "success" not in answer.headers.get("location", "")
    await w.db.refresh(user)
    assert user.full_name == "P"


async def test_an_old_page_without_the_new_field_still_works(world):
    w = world
    user = await sign_in(w.db)
    url = f"/admin/users/{user.id}/edit"
    await w.client.post(url, data={"group_id": str(user.group_id), "full_name": "N"})
    await w.db.refresh(user)
    assert user.pinned_group_id is None
    await w.client.post(url, data={"group_id": str(await group_id(w, "staff")), "full_name": "N"})
    await w.db.refresh(user)
    assert user.pinned_group_id == user.group_id == await group_id(w, "staff")
    edits = (await w.db.execute(select(AdminAuditLog).where(AdminAuditLog.action == "user.edit"))).scalars().all()
    assert [e.after_value["group_id"] for e in edits] == [e.before_value["group_id"] for e in edits[:1]] + [user.group_id]


async def test_an_account_made_on_the_page_keeps_its_group(world):
    w = world
    made = await w.client.post("/admin/users/create", data={
        "username": "new", "email": "p@example.edu", "password": "long enough", "group_id": str(await group_id(w, "staff"))})
    assert made.status_code == 302 and "error" not in made.headers["location"]
    user = (await w.db.execute(select(User).where(User.username == "new"))).scalar_one()
    assert user.pinned_group_id == user.group_id and user.group_set_at.replace(tzinfo=timezone.utc) <= datetime.now(timezone.utc)


# --- the audit page --------------------------------------------------------------------


@pytest.mark.parametrize("action, actor", [
    ("user.group_at_sign_in", "sign-in"), ("apps.session", "application"), ("group_assignment.update", "not recorded")])
async def test_the_audit_page_says_who_did_it(world, action, actor):
    w = world
    await crud.log_admin_action(w.db, user_id=None, action=action, entity_type="user", entity_id="1")
    await w.db.commit()
    page = text_of((await w.client.get("/admin/admin-audit")).text)
    assert f"{actor} {action}" in page
