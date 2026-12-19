############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 101_add_device_linking.py: Device linking authentication
#     tables for CLI/desktop client device pairing.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Add device_link_requests and allowed_device_apps tables.

Revision ID: 101
Revises: 100

Device linking allows headless clients (CLI, desktop) to request access.
The user approves from the web dashboard, and an API key is issued that
respects the user's group settings (api_key_expiry_days, max_api_keys).

RE-RUNNABLE. MariaDB DDL is not transactional; tables are created only when missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "101"
down_revision = "100"
branch_labels = None
depends_on = None


def _has_table(bind, table: str) -> bool:
    return table in sa.inspect(bind).get_table_names()


def upgrade() -> None:
    bind = op.get_bind()

    # Create device_link_requests table
    if not _has_table(bind, "device_link_requests"):
        op.create_table(
            "device_link_requests",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("user_id", sa.Integer(), nullable=True),
            sa.Column("device_name", sa.String(200), nullable=False),
            sa.Column("platform", sa.String(50), nullable=False),
            sa.Column("client_version", sa.String(50), nullable=True),
            sa.Column("ip_address", sa.String(45), nullable=True),
            sa.Column("user_agent", sa.String(500), nullable=True),
            sa.Column("approval_token", sa.String(64), nullable=False),
            sa.Column(
                "status",
                sa.Enum("pending", "approved", "denied", "expired", name="devicelinkrequeststatus"),
                nullable=False,
                server_default="pending",
            ),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("api_key_id", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), onupdate=sa.func.now()),
            sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
            sa.ForeignKeyConstraint(["api_key_id"], ["api_keys.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("approval_token"),
        )
        op.create_index("ix_device_link_requests_status", "device_link_requests", ["status"])
        op.create_index("ix_device_link_requests_token", "device_link_requests", ["approval_token"])

    # Create allowed_device_apps table
    if not _has_table(bind, "allowed_device_apps"):
        op.create_table(
            "allowed_device_apps",
            sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
            sa.Column("app_slug", sa.String(64), nullable=False),
            sa.Column("app_name", sa.String(200), nullable=False),
            sa.Column("description", sa.Text(), nullable=True),
            sa.Column("is_active", sa.Boolean(), nullable=False, server_default="1"),
            sa.Column("created_by", sa.Integer(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
            sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), onupdate=sa.func.now()),
            sa.ForeignKeyConstraint(["created_by"], ["users.id"]),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("app_slug"),
        )
        op.create_index("ix_allowed_device_apps_active", "allowed_device_apps", ["is_active"])


def downgrade() -> None:
    bind = op.get_bind()

    if _has_table(bind, "allowed_device_apps"):
        op.drop_index("ix_allowed_device_apps_active", table_name="allowed_device_apps")
        op.drop_table("allowed_device_apps")

    if _has_table(bind, "device_link_requests"):
        op.drop_index("ix_device_link_requests_token", table_name="device_link_requests")
        op.drop_index("ix_device_link_requests_status", table_name="device_link_requests")
        op.drop_table("device_link_requests")