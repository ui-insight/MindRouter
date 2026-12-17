############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# billing_report.py: Monthly paid-model usage report to a
#     designated finance address.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Automated monthly billing report for paid-model usage.

Aggregates the paid_usage ledger (migration 097) for a calendar month and
emails one designated finance address a per-user, per-model table with the
computed charges. The ledger is the source of truth: cost is summed from what
was actually billed (price snapshotted at completion), never recomputed from
current prices, so a mid-month price change cannot distort a finished month.

Scheduling lives in main.py's ``_billing_report_loop``; this module owns the
render and the send. Duplicate sends are prevented by a compare-and-set
watermark on the app_config row ``billing.last_sent_period`` — the same
pattern the DLP digest uses (dlp_worker._claim_digest_window), because a
read-then-send-then-write sequence let several workers each email the same
report. On send failure the watermark is RESTORED so the month retries rather
than being dropped.
"""

import html as _html
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Config keys (app_config, JSON values).
KEY_ENABLED = "billing.enabled"
KEY_RECIPIENT = "billing.report_recipient"
KEY_REPORT_DAY = "billing.report_day_of_month"
KEY_LAST_SENT = "billing.last_sent_period"


def _period_for(now: datetime, report_day: int) -> Tuple[datetime, datetime, str]:
    """The calendar month to bill, and its "YYYY-MM" label.

    Reports run on ``report_day`` of the current month and bill the PREVIOUS
    calendar month (the month that just closed). Returns (period_start,
    period_end, label) where the window is [start, end).
    """
    # First day of the current month.
    first_this = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    # Last month = the month before that.
    period_end = first_this
    period_start = (first_this - timedelta(days=1)).replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )
    label = period_start.strftime("%Y-%m")
    return period_start, period_end, label


from datetime import timedelta  # noqa: E402  (used by _period_for above)


def render_billing_report(
    rows: List[Dict[str, Any]],
    period_label: str,
    base_url: str = "",
) -> Tuple[str, str]:
    """Return (subject, body_html) for one month's billing report.

    ``rows`` is the output of crud.get_paid_usage_for_period: one dict per
    (user, model) with token sums and summed cost_usd. All interpolated
    values are HTML-escaped. Charges are shown to the cent; the total sums
    the per-row costs (already quantized at write time) so the table foots.
    """
    from backend.app.services import branding as _branding

    app_name = _branding.get_branding()["app_name"]
    subject = f"{app_name} paid-model billing report — {period_label}"

    grand_total = sum((r["cost_usd"] for r in rows), start=0)
    user_rows = []
    for r in rows:
        who = r.get("username") or r.get("billed_to") or r["user_id"]
        user_rows.append(
            "<tr>"
            f"<td>{_html.escape(str(who))}</td>"
            f"<td>{_html.escape(str(r.get('email') or ''))}</td>"
            f"<td><code>{_html.escape(str(r['model']))}</code></td>"
            f"<td style='text-align:right'>{r['prompt_tokens']:,}</td>"
            f"<td style='text-align:right'>{r['completion_tokens']:,}</td>"
            f"<td style='text-align:right'>{r['total_tokens']:,}</td>"
            f"<td style='text-align:right'>${r['cost_usd']:.2f}</td>"
            "</tr>"
        )

    if not user_rows:
        body = (
            f"<p>No paid-model usage was recorded for {period_label}. "
            "No charges are due.</p>"
        )
    else:
        accent_ink = _branding.get_branding()["primary_light_ink"]
        admin = f"{base_url}/admin/billing" if base_url else "/admin/billing"
        body = (
            f"<p>Paid-model usage for <strong>{_html.escape(period_label)}</strong>, "
            "from the usage ledger (prices snapshotted at each completion):</p>"
            '<table border="1" cellpadding="6" cellspacing="0" '
            'style="border-collapse:collapse;">'
            "<tr><th>User</th><th>Email</th><th>Model</th>"
            "<th>Prompt tokens</th><th>Completion tokens</th>"
            "<th>Total tokens</th><th>Charge (USD)</th></tr>"
            f"{''.join(user_rows)}"
            f"<tr><th colspan='6' style='text-align:right'>Total</th>"
            f"<th style='text-align:right'>${grand_total:.2f}</th></tr>"
            "</table>"
            f'<p style="margin:24px 0;"><a href="{admin}" '
            f'style="background:{accent_ink};color:#ffffff;text-decoration:none;'
            'padding:12px 22px;border-radius:6px;font-weight:600;display:inline-block;">'
            "Open billing admin</a></p>"
        )

    return subject, body


async def _claim_period(db, previous_raw, new_label: str) -> bool:
    """Atomically advance the billing watermark from previous_raw to new_label.

    Compare-and-set on the app_config row, exactly like the DLP digest claim:
    the UPDATE only matches while the stored value still equals what this
    worker read, so among N workers that all saw the same stale watermark
    exactly one gets rowcount 1. Returns True only for the owner.
    """
    import json as _json
    from sqlalchemy import select, update
    from sqlalchemy.exc import IntegrityError
    from backend.app.db.models import AppConfig

    # The first report ever has no watermark row, and an UPDATE cannot claim a
    # row that is not there. Create it; losing that race to another worker is
    # fine, because the compare-and-set below still picks one winner.
    present = await db.execute(select(AppConfig.key).where(AppConfig.key == KEY_LAST_SENT))
    if present.first() is None:
        try:
            db.add(AppConfig(key=KEY_LAST_SENT, value=_json.dumps(None)))
            await db.commit()
        except IntegrityError:
            await db.rollback()

    result = await db.execute(
        update(AppConfig)
        .where(
            AppConfig.key == KEY_LAST_SENT,
            AppConfig.value == _json.dumps(previous_raw),
        )
        .values(value=_json.dumps(new_label))
    )
    await db.commit()
    return (getattr(result, "rowcount", 0) or 0) == 1


async def send_monthly_billing_report(
    db,
    *,
    now: Optional[datetime] = None,
    force_period: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Render and send the billing report for the month just closed.

    ``force_period`` (a "YYYY-MM" label) bills a specific month instead of the
    previous one — used by the admin "send now" button. ``dry_run`` renders
    and returns the report without sending or touching the watermark.

    Returns a summary dict {sent, period, recipients, total_usd, rows}.
    Raises nothing for ordinary conditions (not configured, no usage, SMTP
    down) — those are logged and reported in the summary, because a billing
    loop must not crash the worker.
    """
    from backend.app.db import crud
    from backend.app.services import email_service

    now = now or datetime.now(timezone.utc)
    enabled = await crud.get_config_json(db, KEY_ENABLED, False)
    if not enabled and not force_period:
        return {"sent": False, "reason": "disabled"}

    recipient = await crud.get_config_json(db, KEY_RECIPIENT, "")
    recipient = str(recipient or "").strip()

    if force_period:
        label = force_period
        # Bill the named calendar month.
        year, month = (int(x) for x in force_period.split("-"))
        period_start = datetime(year, month, 1, tzinfo=timezone.utc)
        period_end = (period_start + timedelta(days=32)).replace(day=1)
    else:
        period_start, period_end, label = _period_for(now, 0)

    # Aggregate the ledger for the period.
    rows = await crud.get_paid_usage_for_period(db, period_start, period_end)

    # Attach user identity for the report table.
    for r in rows:
        # A deleted account has no user row; billed_to names it instead.
        user = await crud.get_user_by_id(db, r["user_id"]) if r["user_id"] else None
        r["username"] = user.username if user else None
        r["email"] = user.email if user else None

    total_usd = sum((r["cost_usd"] for r in rows), start=0)
    subject, body = render_billing_report(rows, label)

    summary = {
        "sent": False,
        "period": label,
        "recipients": [recipient] if recipient else [],
        "total_usd": str(total_usd),
        "rows": len(rows),
    }

    if dry_run:
        summary["dry_run"] = True
        summary["subject"] = subject
        return summary

    if not recipient:
        logger.warning("billing_report_no_recipient period=%s", label)
        summary["reason"] = "no recipient configured"
        return summary

    # Claim the period BEFORE sending (compare-and-set watermark).
    previous_raw = await crud.get_config_json(db, KEY_LAST_SENT, None)
    if previous_raw == label:
        # Already sent this month.
        summary["reason"] = "already sent"
        return summary
    if not await _claim_period(db, previous_raw, label):
        logger.info("billing_report_claimed_elsewhere period=%s", label)
        summary["reason"] = "claimed elsewhere"
        return summary

    config = await email_service.get_smtp_config(db)
    if not email_service.is_smtp_configured(config):
        # Restore the watermark so a later configured SMTP can still send.
        await crud.set_config(db, KEY_LAST_SENT, previous_raw)
        await db.commit()
        summary["reason"] = "smtp not configured"
        return summary

    sent = await email_service.send_notification_email(
        config, [recipient], subject, body,
    )
    if sent <= 0:
        # Do NOT keep the advanced watermark on send failure: restore so the
        # next cycle retries this month instead of dropping it.
        logger.exception("billing_report_send_failed period=%s", label)
        try:
            await crud.set_config(db, KEY_LAST_SENT, previous_raw)
            await db.commit()
        except Exception:
            logger.exception("billing_report_watermark_restore_failed")
        summary["reason"] = "send failed"
        return summary

    summary["sent"] = True
    logger.info(
        "billing_report_sent period=%s recipient=%s rows=%d total=%s",
        label, recipient, len(rows), total_usd,
    )
    return summary


async def billing_report_loop() -> None:
    """Periodic loop: send the monthly billing report when due.

    Wakes hourly (with jitter so workers don't align), checks whether today
    is the configured report day and the previous month hasn't been billed
    yet, and sends. The compare-and-set watermark is the dedup — no advisory
    lock needed. Sleep-first so a restart doesn't fire immediately.
    """
    import asyncio
    import random

    from backend.app.db.session import get_async_db_context

    while True:
        try:
            await asyncio.sleep(3600 + random.uniform(0, 300))
            async with get_async_db_context() as db:
                from backend.app.db import crud

                enabled = await crud.get_config_json(db, KEY_ENABLED, False)
                if not enabled:
                    continue
                report_day = await crud.get_config_json(db, KEY_REPORT_DAY, 1)
                try:
                    report_day = int(report_day)
                except (TypeError, ValueError):
                    report_day = 1
                now = datetime.now(timezone.utc)
                if now.day != report_day:
                    continue
                await send_monthly_billing_report(db)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("billing_report_loop_error")