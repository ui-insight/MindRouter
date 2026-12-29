############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# test_billing.py: Paid models — pricing, paid keys, usage
#     ledger, and the monthly billing report (migrations
#     095-097).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Paid-model billing.

Four cooperating pieces, each with a property whose absence would be a
money bug rather than a cosmetic one:

  * a model is billable only when is_paid AND both prices are set — a
    flagged model with a missing price must stay free, not bill at zero or
    crash the ledger write
  * only an admin-approved paid key may call a billable model; the gate
    fails closed (403), never silently serves a paid model to a free key
  * the ledger write is idempotent on request_uuid — the completion path
    retries, and a retry must not bill twice
  * the monthly report sums what was actually billed (price snapshotted at
    completion), escapes every interpolated value, and dedups sends with a
    compare-and-set watermark that is restored on failure so a month retries

Source-contract style where importing the route/inference chain is forbidden
at test-module level; the pure logic (cost computation, report rendering,
pricing validation) is executed for real against an in-memory schema.
"""

import decimal
import importlib.util
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("aiosqlite")

_APP = Path(__file__).resolve().parents[2]


@pytest.fixture
async def db():
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.db.models import Base

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    names = ("groups", "users", "quotas", "app_config", "models", "api_keys",
             "paid_key_requests", "paid_usage")
    tables = [Base.metadata.tables[t] for t in names]
    async with engine.begin() as conn:
        await conn.run_sync(lambda s: Base.metadata.create_all(s, tables=tables))
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        yield session
    await engine.dispose()


def _load_billing():
    """Load billing_report.py with stubbed branding/email (no SMTP chain)."""
    saved = {k: __import__("sys").modules.get(k) for k in
             ("backend", "backend.app", "backend.app.services",
              "backend.app.services.branding", "backend.app.services.email_service")}
    import sys
    sys.modules["backend"] = MagicMock()
    sys.modules["backend.app"] = MagicMock()
    services = MagicMock()
    sys.modules["backend.app.services"] = services
    branding = MagicMock()
    branding.get_branding.return_value = {
        "app_name": "MindRouter", "primary_light_ink": "#0d6efd",
    }
    sys.modules["backend.app.services.branding"] = branding
    email_service = MagicMock()
    email_service.is_smtp_configured.return_value = True
    email_service.get_smtp_config = AsyncMock(return_value={})
    email_service.send_notification_email = AsyncMock(return_value=1)
    sys.modules["backend.app.services.email_service"] = email_service
    try:
        spec = importlib.util.spec_from_file_location(
            "billing_report_under_test", _APP / "services" / "billing_report.py",
            submodule_search_locations=[],
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, email_service
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


class TestPricing:
    """Model.is_billable: the billable gate (migration 095)."""

    def _model(self, **kw):
        from backend.app.db.models import Model

        defaults = dict(
            name="paid-model", is_paid=False,
            price_per_million_prompt=None, price_per_million_completion=None,
        )
        defaults.update(kw)
        return Model(**defaults)

    def test_free_by_default(self):
        assert not self._model().is_billable

    def test_paid_flag_alone_is_not_billable(self):
        """A flagged model with no prices must stay free, not bill at zero."""
        assert not self._model(is_paid=True).is_billable

    def test_both_prices_required(self):
        assert not self._model(is_paid=True, price_per_million_prompt=decimal.Decimal("2.5")).is_billable
        assert not self._model(is_paid=True, price_per_million_completion=decimal.Decimal("10")).is_billable

    def test_billable_when_paid_and_both_prices(self):
        m = self._model(
            is_paid=True,
            price_per_million_prompt=decimal.Decimal("2.5"),
            price_per_million_completion=decimal.Decimal("10"),
        )
        assert m.is_billable


class TestCostComputation:
    """crud.compute_paid_cost: the ledger's money math."""

    def _cost(self, p, c, pp, pc):
        from backend.app.db import crud

        return crud.compute_paid_cost(p, c, decimal.Decimal(pp), decimal.Decimal(pc))

    def test_simple_case(self):
        # 1M prompt @ $2.5 + 1M completion @ $10 = $12.50
        assert self._cost(1_000_000, 1_000_000, "2.5", "10") == decimal.Decimal("12.500000")

    def test_fractional_tokens(self):
        # 500k prompt @ $2.5 = $1.25; 250k completion @ $10 = $2.50 → $3.75
        assert self._cost(500_000, 250_000, "2.5", "10") == decimal.Decimal("3.750000")

    def test_zero_tokens_is_zero(self):
        assert self._cost(0, 0, "2.5", "10") == decimal.Decimal("0.000000")

    def test_quantized_to_six_places(self):
        # 1 token @ $2.5/1M = 0.0000025 → quantized half-up to 0.000003
        result = self._cost(1, 0, "2.5", "10")
        assert result == decimal.Decimal("0.000003")
        assert -result.as_tuple().exponent <= 6


class TestReportRendering:
    """billing_report.render_billing_report: escaping and totals."""

    def _render(self, rows, period="2026-11"):
        br, _ = _load_billing()
        return br.render_billing_report(rows, period)

    def test_empty_report_says_no_charges(self):
        subject, body = self._render([])
        assert "2026-11" in subject
        assert "No paid-model usage" in body

    def test_rows_are_escaped(self):
        rows = [{
            "user_id": 1, "username": "<script>alert(1)</script>",
            "email": "x@y.z", "model": "m</model>",
            "prompt_tokens": 100, "completion_tokens": 50,
            "total_tokens": 150, "cost_usd": decimal.Decimal("1.234567"),
        }]
        _, body = self._render(rows)
        assert "<script>" not in body
        assert "&lt;script&gt;" in body
        assert "$1.23" in body

    def test_total_sums_row_costs(self):
        rows = [
            {"user_id": 1, "username": "a", "email": "a@x", "model": "m",
             "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
             "cost_usd": decimal.Decimal("1.000000")},
            {"user_id": 2, "username": "b", "email": "b@x", "model": "m",
             "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
             "cost_usd": decimal.Decimal("2.500000")},
        ]
        _, body = self._render(rows)
        assert "$3.50" in body
        # Each row shows its own charge, not the last row's.
        assert "$1.00" in body and body.count("$2.50") == 1

    def test_a_deleted_account_is_still_named(self):
        rows = [{"user_id": None, "billed_to": "gone <gone@x.edu>", "username": None, "email": None,
                 "model": "m", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                 "cost_usd": decimal.Decimal("4.000000")}]
        _, body = self._render(rows)
        assert "gone &lt;gone@x.edu&gt;" in body


class TestFirstReportClaim:
    async def test_the_first_period_can_be_claimed_exactly_once(self, db):
        from backend.app.services import billing_report as br

        # No watermark row exists until the first report.
        assert await br._claim_period(db, None, "2026-11") is True
        assert await br._claim_period(db, None, "2026-11") is False
        assert await br._claim_period(db, "2026-11", "2026-12") is True


class TestLedgerIdempotency:
    """crud.record_paid_usage: a retry must not bill twice."""

    async def test_duplicate_request_uuid_returns_existing(self, db):
        from backend.app.db import crud
        from backend.app.db.models import Group, User

        group = Group(name="students", display_name="Students", token_budget=1, rpm_limit=30)
        db.add(group)
        await db.flush()
        user = await crud.create_user(db=db, username="u1", email="u1@x", group_id=group.id)
        key_hash = "h" * 64

        row1 = await crud.record_paid_usage(
            db, user_id=user.id, api_key_id=1, model="m",
            prompt_tokens=100, completion_tokens=50,
            price_per_million_prompt=decimal.Decimal("2.5"),
            price_per_million_completion=decimal.Decimal("10"),
            request_uuid="uuid-1",
        )
        row2 = await crud.record_paid_usage(
            db, user_id=user.id, api_key_id=1, model="m",
            prompt_tokens=100, completion_tokens=50,
            price_per_million_prompt=decimal.Decimal("2.5"),
            price_per_million_completion=decimal.Decimal("10"),
            request_uuid="uuid-1",
        )
        assert row1.id == row2.id  # same row, not a second billing
        # cost = 100/1e6*2.5 + 50/1e6*10 = 0.00025 + 0.0005 = 0.00075
        assert row1.cost_usd == decimal.Decimal("0.000750")


class TestPaidKeyFlow:
    """The paid-key request/approve flow (migration 096)."""

    async def test_approve_marks_key_paid(self, db):
        from backend.app.db import crud
        from backend.app.db.models import Group, User

        group = Group(name="students", display_name="Students", token_budget=1, rpm_limit=30)
        db.add(group)
        await db.flush()
        user = await crud.create_user(db=db, username="u1", email="u1@x", group_id=group.id)
        key = await crud.create_api_key(
            db=db, user_id=user.id, key_hash="h" * 64, key_prefix="mr2_test",
            name="test key",
        )
        req = await crud.create_paid_key_request(
            db=db, api_key_id=key.id, user_id=user.id,
            billing_account_code="BILL-123",
        )
        assert req.status.value == "pending"
        assert not key.is_paid

        reviewed = await crud.review_paid_key_request(
            db=db, request_id=req.id, reviewer_id=user.id, approved=True,
        )
        assert reviewed.status.value == "approved"
        assert key.is_paid is True
        assert key.billing_account_code == "BILL-123"

    async def test_deny_leaves_key_unpaid(self, db):
        from backend.app.db import crud
        from backend.app.db.models import Group, User

        group = Group(name="students", display_name="Students", token_budget=1, rpm_limit=30)
        db.add(group)
        await db.flush()
        user = await crud.create_user(db=db, username="u1", email="u1@x", group_id=group.id)
        key = await crud.create_api_key(
            db=db, user_id=user.id, key_hash="h" * 64, key_prefix="mr2_test",
            name="test key",
        )
        req = await crud.create_paid_key_request(
            db=db, api_key_id=key.id, user_id=user.id,
            billing_account_code="BILL-123",
        )
        await crud.review_paid_key_request(
            db=db, request_id=req.id, reviewer_id=user.id, approved=False,
        )
        assert key.is_paid is False


class TestPaidGateSource:
    """The inference gate, checked by source inspection (importing
    inference.py pulls the DB/telemetry chain)."""

    def _src(self):
        return (_APP / "services" / "inference.py").read_text()

    def test_gate_exists_and_fails_closed(self):
        src = self._src()
        assert "check_paid_model_access" in src
        i = src.index("async def check_paid_model_access")
        block = src[i:i + 900]
        # Refuses a billable model to a non-paid key with a 403.
        assert "403" in block or "HTTP_403_FORBIDDEN" in block
        assert "is_paid" in block

    def test_paid_models_skip_the_budget_gate(self):
        src = self._src()
        assert "skip_budget=paid_model is not None" in src

    def test_paid_models_skip_quota_deduction(self):
        src = self._src()
        # The ledger write replaces update_quota_usage on the paid path.
        assert "record_paid_usage" in src
        i = src.index("if paid_snapshot is not None:")
        block = src[i:i + 1200]
        assert "record_paid_usage" in block
        assert "update_quota_usage" in block  # the else branch

    def test_all_entry_points_gated(self):
        src = self._src()
        # chat, stream_chat, embedding, rerank, score, image, ollama_chat,
        # stream_ollama_chat — eight call sites.
        assert src.count("check_paid_model_access(self.db") == 8

    def test_ledger_write_is_idempotent_on_request_uuid(self):
        src = (_APP / "db" / "crud.py").read_text()
        i = src.index("async def record_paid_usage")
        block = src[i:i + 1200]
        assert "request_uuid" in block
        assert "existing" in block.lower()


class TestBillingReportSource:
    """The report's dedup and failure handling (source contract)."""

    def _src(self):
        return (_APP / "services" / "billing_report.py").read_text()

    def test_cas_watermark_claim(self):
        src = self._src()
        assert "_claim_period" in src
        i = src.index("async def _claim_period")
        block = src[i:src.index("async def send_monthly_billing_report")]
        assert "AppConfig.value ==" in block  # compare-and-set
        assert "rowcount" in block

    def test_watermark_restored_on_send_failure(self):
        src = self._src()
        i = src.index("billing_report_send_failed")
        block = src[i:i + 600]
        assert "set_config" in block  # restore so the month retries

    def test_report_sums_ledger_not_current_prices(self):
        src = self._src()
        assert "get_paid_usage_for_period" in src

    def test_loop_is_scheduled_in_main(self):
        main = (_APP / "main.py").read_text()
        assert "billing_report_loop" in main
        assert "_billing_task" in main