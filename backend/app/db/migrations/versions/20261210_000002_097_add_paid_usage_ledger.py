############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 097_add_paid_usage_ledger.py: Durable paid-model usage
#     ledger for billing (tokens + price snapshot + cost).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""paid_usage ledger table for billing.

Revision ID: 097
Revises: 096

One row per paid-model completion, written in the same transaction as the
request's completion accounting. This is the source of truth for the monthly
billing report and is deliberately NOT touched by retention.

WHY A LEDGER AND NOT THE ARCHIVED OFFSETS: the requests table's archived_*
offsets are per-user (quotas), per-key (api_keys), and per-model
(model_archived_stats) — three separate dimensions with no user x model cross.
Once retention deletes request rows (~90 days at tier 1), a per-user
per-model bill for an older month cannot be reconstructed from them. A ledger
row written at completion survives indefinitely and carries everything a bill
needs: the tokens, the price in force at the time (snapshotted, so a later
price change never distorts an incurred bill), and the computed cost.

request_uuid is unique so the completion path's retries cannot bill twice.
DECIMAL(12,6) keeps money exact.

RE-RUNNABLE. MariaDB DDL is not transactional; the table and its indexes are
created only when absent.
"""

from alembic import op
import sqlalchemy as sa

revision = "097"
down_revision = "096"
branch_labels = None
depends_on = None


def _has_table(bind, name: str) -> bool:
    return name in sa.inspect(bind).get_table_names()


def upgrade() -> None:
    bind = op.get_bind()
    if _has_table(bind, "paid_usage"):
        return

    # op.create_table with string FK references (the migration-045 pattern):
    # Alembic resolves "users.id" / "api_keys.id" against the LIVE database,
    # so no local MetaData needs those tables. A standalone sa.Table with a
    # fresh MetaData() fails to resolve the FK targets
    # (NoReferencedTableError) — the same trap as migration 096.
    op.create_table(
        "paid_usage",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("api_key_id", sa.Integer(), sa.ForeignKey("api_keys.id"), nullable=False),
        sa.Column("model", sa.String(200), nullable=False),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("price_per_million_prompt", sa.Numeric(12, 6), nullable=False),
        sa.Column("price_per_million_completion", sa.Numeric(12, 6), nullable=False),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("request_uuid", sa.String(36), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("request_uuid", name="uq_paid_usage_request_uuid"),
    )
    op.create_index("ix_paid_usage_user_created", "paid_usage", ["user_id", "created_at"])
    op.create_index("ix_paid_usage_created", "paid_usage", ["created_at"])


def downgrade() -> None:
    # Drops the billing ledger. Past bills are unrecoverable afterwards — the
    # requests table's archived offsets cannot reconstruct user x model.
    bind = op.get_bind()
    if _has_table(bind, "paid_usage"):
        op.drop_table("paid_usage")