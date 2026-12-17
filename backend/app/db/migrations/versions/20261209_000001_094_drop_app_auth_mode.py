############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 094_drop_app_auth_mode.py: Remove the apps.app_auth_mode
#     column left by the reverted registered-app OID flow.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Drop the apps.app_auth_mode column.

Revision ID: 094
Revises: 093

Migration 093 added ``apps.app_auth_mode`` for a registered-app
DefaultAzureCredential ("app credential") session mode. That feature was
reverted before release: the column shipped to production (prod is at 093)
but no code reads it any more, so it is dead weight. This migration drops it
so the schema matches the code.

The column is nullable-free with a server default, so dropping it is a plain
``DROP COLUMN`` — instant on MariaDB for a table this size, no rewrite.

RE-RUNNABLE. MariaDB DDL is not transactional: if the drop failed under a
lock wait, the revision would stay at 093 and a plain re-run would die on
"unknown column". The column is therefore dropped only when present.
"""

from alembic import op
import sqlalchemy as sa

revision = "094"
down_revision = "093"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "apps", "app_auth_mode"):
        op.drop_column("apps", "app_auth_mode")


def downgrade() -> None:
    # Restore the column so a rollback to 093 is possible. It carries no
    # meaningful data any more (the feature is gone), so it comes back with
    # its original default.
    bind = op.get_bind()
    if not _has_column(bind, "apps", "app_auth_mode"):
        op.add_column(
            "apps",
            sa.Column(
                "app_auth_mode",
                sa.String(20),
                nullable=False,
                server_default="id_token",
            ),
        )