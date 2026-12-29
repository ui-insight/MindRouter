############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# Migration 102: let paid_usage rows outlive their account
#
############################################################

"""Let paid_usage rows outlive the user and key they were billed to.

Revision ID: 102
Revises: 097

``paid_usage.user_id`` and ``api_key_id`` were NOT NULL foreign keys, so a user
with paid usage could not be deleted. Both become nullable, and ``billed_to``
keeps the name and email of a deleted account so its charges can still be
reported.

RE-RUNNABLE. MariaDB DDL is not transactional: the column is added only when
missing, and the nullability changes are idempotent.

The downgrade drops ``billed_to`` but leaves the two columns nullable: rows of
deleted accounts hold NULL there, and a billing row must not be deleted or
invented to satisfy a downgrade.
"""

from alembic import op
import sqlalchemy as sa

revision = "102"
down_revision = "097"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if not _has_column(bind, "paid_usage", "billed_to"):
        op.add_column("paid_usage", sa.Column("billed_to", sa.String(600), nullable=True))
    op.alter_column("paid_usage", "user_id", existing_type=sa.Integer(), nullable=True)
    op.alter_column("paid_usage", "api_key_id", existing_type=sa.Integer(), nullable=True)


def downgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "paid_usage", "billed_to"):
        op.drop_column("paid_usage", "billed_to")
