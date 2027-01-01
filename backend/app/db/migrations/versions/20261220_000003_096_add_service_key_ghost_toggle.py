############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 096_add_service_key_ghost_toggle.py: Service-key ghost
#     toggle for forwarded-user attribution
#     (F-4ce508346b / Vuln 1 follow-up).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Service-key ghost-creation toggle.

Revision ID: 096
Revises: 095

One additive column on ``api_keys``:

  * ``allow_ghost_creation`` (bool, default 0) — when True on a promoted
    service key, each request is attributed to the user named in the
    forwarded-user email header (an existing account, or a ghost account
    minted for an unseen email). When False the header is ignored and the
    request lands on the key's owner. Set by the admin at approval time.

RE-RUNNABLE. MariaDB DDL is not transactional; the column is added only when
missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "096"
down_revision = "095"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if not _has_column(bind, "api_keys", "allow_ghost_creation"):
        op.add_column(
            "api_keys",
            sa.Column(
                "allow_ghost_creation",
                sa.Boolean(),
                nullable=False,
                server_default=sa.text("0"),
            ),
        )


def downgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "api_keys", "allow_ghost_creation"):
        op.drop_column("api_keys", "allow_ghost_creation")