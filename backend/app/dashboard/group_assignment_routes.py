############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# group_assignment_routes.py: Admin page "Who decides a person's group"
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Admin page for core/group_assignment.py.

Every button sends the revision the page was made from. All of them end in
services/group_assignment.save(), as the admin API does, so the checks, the
audit entry and the protection against overwriting a colleague are the same.
"""

from typing import Optional
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.group_assignment import MODES, AssignmentError
from backend.app.dashboard.routes import (
    _admin_masquerade_context,
    _require_dashboard_admin,
    get_client_ip,
    get_session_user_id,
    templates,
)
from backend.app.db import crud
from backend.app.db.session import get_async_db
from backend.app.services import group_assignment
from backend.app.settings import get_settings

group_rules_router = APIRouter(tags=["group-assignment-admin"])

PAGE = "/admin/group-rules"
MAX_LISTED = 200  # people in the "who would move" table


def _back(kind: str, message: str) -> RedirectResponse:
    return RedirectResponse(f"{PAGE}?{kind}={quote_plus(message)}", status_code=302)


@group_rules_router.get(PAGE, response_class=HTMLResponse)
async def group_rules_page(
    request: Request,
    success: Optional[str] = None,
    error: Optional[str] = None,
    show: Optional[str] = None,
    db: AsyncSession = Depends(get_async_db),
):
    """The three choices, the rules, and what each choice would do."""
    user_id = get_session_user_id(request)
    if not user_id:
        return RedirectResponse(url="/login", status_code=302)
    user = await crud.get_user_by_id(db, user_id)
    if not user or not user.is_active or not user.group or not user.group.has_admin_read:
        return RedirectResponse(url="/dashboard", status_code=302)

    assignment = await group_assignment.load(db)
    rows = await group_assignment.preview(db, assignment) if assignment.rules else {}
    show = show if show in rows else None
    moving = [r for r in rows[show] if r.moves] if show else []
    people = rows.get("entra", [])
    groups = await group_assignment.groups_by_name(db)
    default_group = group_assignment.default_group(groups)
    ordinary = {g.id for g in groups.values() if not g.has_admin_read}
    return templates.TemplateResponse(
        request, "admin/group_rules.html",
        {
            "request": request,
            "user": user,
            **await _admin_masquerade_context(request, user, db),
            "assignment": assignment,
            "groups": groups,
            "ordinary_groups": [g for g in groups.values() if g.id in ordinary],
            "default_name": get_settings().azure_ad_default_group,
            "default_group": default_group,
            "entra_problem": group_assignment.current_entra_problem(),
            "lookup_failure": await group_assignment.lookup_status(db) if assignment.asks_entra else None,
            "fitted": await group_assignment.people_per_rule(db),
            "counts": {mode: group_assignment.preview_counts(r) for mode, r in rows.items()},
            "people": {
                "all": len(people),
                "checked": sum(r.answered for r in people),
                "app_only": sum(r.user.last_direct_login_at is None for r in people),
                # Whose choice would be set aside: not administrators and auditors.
                "chosen": sum(r.user.pinned_group_id in ordinary and not (r.now and r.now.has_admin_read) for r in people),
            },
            "show": show,
            "moving": moving[:MAX_LISTED],
            "moving_total": len(moving),
            "success": success,
            "error": error,
        },
    )


async def _save(request: Request, db: AsyncSession, admin, revision: int, new: dict, done: str) -> RedirectResponse:
    try:
        await group_assignment.save(
            db, {**new, "revision": revision}, actor_id=admin.id, ip_address=get_client_ip(request)
        )
        await db.commit()
    except AssignmentError as e:
        await db.rollback()
        return _back("error", str(e))
    return _back("success", done)


@group_rules_router.post(f"{PAGE}/choice")
async def save_choice(
    request: Request,
    decided_by: str = Form(...),
    revision: int = Form(...),
    trial: Optional[str] = Form(None),
    db: AsyncSession = Depends(get_async_db),
):
    """Who decides."""
    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce
    if decided_by not in MODES:
        return _back("error", "Choose who decides.")
    return await _save(request, db, admin, revision, {"decided_by": decided_by, "trial": trial == "on"}, "Saved.")


@group_rules_router.post(f"{PAGE}/add")
async def add_rule(
    request: Request,
    revision: int = Form(...),
    kind: str = Form(...),
    value: str = Form(""),
    group: str = Form(""),
    label: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Add a rule at the end of the list."""
    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce
    rules = [r.as_dict() for r in (await group_assignment.load(db)).rules]
    rules.append({"kind": kind, "value": value, "group": group, "label": label})
    return await _save(request, db, admin, revision, {"rules": rules}, "Rule added.")


@group_rules_router.post(f"{PAGE}/change")
async def change_rule(
    request: Request,
    revision: int = Form(...),
    key: str = Form(...),
    action: str = Form(...),
    group: str = Form(""),
    label: str = Form(""),
    db: AsyncSession = Depends(get_async_db),
):
    """Move a rule up or down, edit or delete it."""
    admin, bounce = await _require_dashboard_admin(request, db)
    if bounce:
        return bounce
    assignment = await group_assignment.load(db)
    current = assignment.rules
    at = next((i for i, r in enumerate(current) if r.key == key), None)
    if at is None:
        return _back("error", "This rule does not exist any more.")
    rules = [r.as_dict() for r in current]
    if action == "delete":
        del rules[at]
        done = "Rule deleted. " + (
            "The people it placed keep their group." if assignment.mode == "mindrouter"
            else "The people it placed are decided again at their next sign-in."
        )
    elif action in ("up", "down"):
        to = at + (1 if action == "down" else -1)
        if not 0 <= to < len(rules):
            return _back("error", "The rule is at the end of the list already.")
        rules[at], rules[to] = rules[to], rules[at]
        done = "Order saved."
    elif action == "edit":
        rules[at] = {**rules[at], "group": group, "label": label}
        done = "Rule saved."
    else:
        return _back("error", "Unknown action.")
    return await _save(request, db, admin, revision, {"rules": rules}, done)
