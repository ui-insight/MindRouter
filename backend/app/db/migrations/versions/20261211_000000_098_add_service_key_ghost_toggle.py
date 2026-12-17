############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 098_add_service_key_ghost_toggle.py: Service-key ghost
#     toggle + assertion secret for signed identity
#     attribution (F-4ce508346b / Vuln 1 follow-up).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Service-key ghost-creation toggle and per-key assertion secret.

Revision ID: 098
Revises: 097

Two additive columns on ``api_keys``:

  * ``allow_ghost_creation`` (bool, default 0) — when False, a forwarded-user
    email only attributes to an EXISTING account; an unseen email is refused
    instead of minting a ghost account. Ghost creation is the stronger
    privilege, so it is opt-in per key, set by the admin at approval time.
  * ``assertion_secret_hash`` (sha256 hex, nullable) — the hash of the
    per-key secret the app uses to sign the asserted end-user email
    (X-MindRouter-User-Signature). Minted when the key is promoted to service
    status; the plaintext is shown to the operator once and stored nowhere,
    exactly like an API key. NULL for keys promoted before this migration.

RE-RUNNABLE. MariaDB DDL is not transactional; each column is added only when
missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "098"
down_revision = "097"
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
    if not _has_column(bind, "api_keys", "assertion_secret_hash"):
        op.add_column(
            "api_keys",
            sa.Column("assertion_secret_hash", sa.String(64), nullable=True),
        )


def downgrade() -> None:
    bind = op.get_bind()
    for column in ("assertion_secret_hash", "allow_ghost_creation"):
        if _has_column(bind, "api_keys", column):
            op.drop_column("api_keys", column)