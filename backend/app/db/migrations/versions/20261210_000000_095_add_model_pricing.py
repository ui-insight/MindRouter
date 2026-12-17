############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 095_add_model_pricing.py: Per-model pricing for paid
#     models (is_paid + USD-per-1M-token prompt/completion
#     rates).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Per-model pricing columns on the models table.

Revision ID: 095
Revises: 094

A model is billable only when ``is_paid`` AND both prices are set; otherwise
it behaves exactly as a free model. Prices are USD per 1,000,000 tokens
(separate prompt and completion rates, matching how inference cost actually
accrues). DECIMAL(12,6) keeps money exact — a Float would drift on sums.

The price in force at completion is snapshotted onto each paid_usage ledger
row (migration 097), so a later price change never distorts a bill already
incurred.

All three columns are additive with defaults/nullability that leave existing
models untouched: is_paid defaults to 0 (false), the prices are nullable.
Instant on MariaDB, no table rewrite.

RE-RUNNABLE. MariaDB DDL is not transactional: if a column add failed under a
lock wait, the revision would stay at 094 and a plain re-run would die on
"Duplicate column". Each column is therefore added only when missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "095"
down_revision = "094"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if not _has_column(bind, "models", "is_paid"):
        op.add_column(
            "models",
            sa.Column("is_paid", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        )
    if not _has_column(bind, "models", "price_per_million_prompt"):
        op.add_column(
            "models",
            sa.Column("price_per_million_prompt", sa.Numeric(12, 6), nullable=True),
        )
    if not _has_column(bind, "models", "price_per_million_completion"):
        op.add_column(
            "models",
            sa.Column("price_per_million_completion", sa.Numeric(12, 6), nullable=True),
        )


def downgrade() -> None:
    # Removes pricing; paid models revert to free behaviour. The ledger and
    # paid-key tables (096/097) are untouched by this rollback.
    bind = op.get_bind()
    for column in ("price_per_million_completion", "price_per_million_prompt", "is_paid"):
        if _has_column(bind, "models", column):
            op.drop_column("models", column)