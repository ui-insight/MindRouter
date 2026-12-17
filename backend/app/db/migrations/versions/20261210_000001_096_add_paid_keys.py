############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 096_add_paid_keys.py: Paid-key entitlement — the
#     paid_key_requests table and the is_paid /
#     billing_account_code columns on api_keys.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Paid-key request table and api_keys entitlement columns.

Revision ID: 096
Revises: 095

A user requests a paid key by designating one of their existing keys and
supplying an institutional billing account code; an admin verifies the code
exists and approves or denies (mirrors the service-key flow, migration 045).
On approval the designated key gets ``is_paid=True`` and the code recorded,
in the same transaction, so the inference gate reads the entitlement from the
key alone with no join.

``paid_key_requests`` mirrors ``service_key_requests``: a pending row per
request, reviewed_by/reviewed_at/review_notes for the audit trail. The
api_keys columns are additive with defaults that leave every existing key
unpaid.

RE-RUNNABLE. MariaDB DDL is not transactional. The table is created only when
absent and each column added only when missing, so a partial failure can be
re-run.
"""

from alembic import op
import sqlalchemy as sa

revision = "096"
down_revision = "095"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def _has_table(bind, name: str) -> bool:
    return name in sa.inspect(bind).get_table_names()


def upgrade() -> None:
    bind = op.get_bind()

    if not _has_table(bind, "paid_key_requests"):
        # op.create_table with string FK references (the migration-045
        # pattern): Alembic resolves "api_keys.id" / "users.id" against the
        # LIVE database, so no local MetaData needs those tables. Building a
        # standalone sa.Table with a fresh MetaData() instead fails to resolve
        # the FK targets (NoReferencedTableError).
        #
        # Enum stored as its Python value (pending/approved/denied), matching
        # the other request-status enums in this schema.
        op.create_table(
            "paid_key_requests",
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column("api_key_id", sa.Integer(), sa.ForeignKey("api_keys.id"), nullable=False),
            sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
            sa.Column("billing_account_code", sa.String(100), nullable=False),
            sa.Column("notes", sa.Text(), nullable=True),
            sa.Column(
                "status",
                sa.Enum("pending", "approved", "denied", name="paidkeyrequeststatus"),
                nullable=False,
                server_default="pending",
            ),
            sa.Column("reviewed_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
            sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("review_notes", sa.Text(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        )
        op.create_index("ix_paid_key_requests_status", "paid_key_requests", ["status"])

    if not _has_column(bind, "api_keys", "is_paid"):
        op.add_column(
            "api_keys",
            sa.Column("is_paid", sa.Boolean(), nullable=False, server_default=sa.text("0")),
        )
    if not _has_column(bind, "api_keys", "billing_account_code"):
        op.add_column(
            "api_keys",
            sa.Column("billing_account_code", sa.String(100), nullable=True),
        )
    # Index for the gate's "find paid keys" scans and admin listing.
    existing = {ix["name"] for ix in sa.inspect(bind).get_indexes("api_keys")}
    if "ix_api_keys_is_paid" not in existing:
        op.create_index("ix_api_keys_is_paid", "api_keys", ["is_paid"])


def downgrade() -> None:
    bind = op.get_bind()
    for column in ("billing_account_code", "is_paid"):
        if _has_column(bind, "api_keys", column):
            op.drop_column("api_keys", column)
    existing = {ix["name"] for ix in sa.inspect(bind).get_indexes("api_keys")}
    if "ix_api_keys_is_paid" in existing:
        op.drop_index("ix_api_keys_is_paid", table_name="api_keys")
    if _has_table(bind, "paid_key_requests"):
        op.drop_table("paid_key_requests")