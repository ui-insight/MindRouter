############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 097_add_forwarded_user_allowlists.py: Per-service-key source-IP
#     and email-domain allowlists for forwarded-user attribution
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Forwarded-user attribution allowlists.

Two additive columns on ``api_keys``:

  * ``forwarded_allowed_ips`` (TEXT, nullable) — comma-separated CIDR
    ranges (bare IPs are accepted as /32 or /128) from which the
    forwarded-user email header may be honoured for this service key.
    A request from an address outside the list is refused with 403.
  * ``forwarded_allowed_domains`` (TEXT, nullable) — comma-separated
    email domain suffixes (e.g. ``montana.edu``). A suffix matches the
    domain itself and every subdomain, so ``montana.edu`` covers
    ``student.montana.edu`` and ``msu.montana.edu``. A forwarded email
    outside the list is refused with 403.

Both are set by the admin at approval time, alongside the ghost toggle
(migration 096), and both are MANDATORY while the toggle is on: the
approval handler refuses to persist a key missing either, and
``authenticate_request`` refuses 403 before reading the header for any
key that somehow has one unset. The columns stay nullable so the
toggle-off case (header ignored) needs no values.

RE-RUNNABLE. MariaDB DDL is not transactional; each column is added
only when missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "097"
down_revision = "096"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if not _has_column(bind, "api_keys", "forwarded_allowed_ips"):
        op.add_column(
            "api_keys",
            sa.Column("forwarded_allowed_ips", sa.Text(), nullable=True),
        )
    if not _has_column(bind, "api_keys", "forwarded_allowed_domains"):
        op.add_column(
            "api_keys",
            sa.Column("forwarded_allowed_domains", sa.Text(), nullable=True),
        )


def downgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "api_keys", "forwarded_allowed_domains"):
        op.drop_column("api_keys", "forwarded_allowed_domains")
    if _has_column(bind, "api_keys", "forwarded_allowed_ips"):
        op.drop_column("api_keys", "forwarded_allowed_ips")
