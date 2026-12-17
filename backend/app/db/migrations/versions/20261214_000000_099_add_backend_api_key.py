############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 099_add_backend_api_key.py: Per-backend outbound API key
#     so external OpenAI-compatible providers (registered as
#     vllm/diffusion/video/... backends) can be called with
#     an Authorization: Bearer credential.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Add the per-backend outbound api_key column.

Revision ID: 099
Revises: 098

A single nullable ``api_key`` column on ``backends`` (VARCHAR(500)). When
set, every gateway-originated call to that backend — inference proxy,
health check, discovery — carries ``Authorization: Bearer <key>``. Empty or
NULL keeps the legacy behavior (no header), so existing internal backends
are unaffected.

The value is a PLAINTEXT shared secret, like ``nodes.sidecar_key``; it is
redacted from config exports (crud._SECRET_TABLE_COLUMNS) and is never
rendered back into an admin page (the admin API returns ``api_key_set``).

RE-RUNNABLE. MariaDB DDL is not transactional; the column is added only when
missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "099"
down_revision = "098"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    if not _has_column(bind, "backends", "api_key"):
        op.add_column(
            "backends",
            sa.Column("api_key", sa.String(500), nullable=True),
        )


def downgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "backends", "api_key"):
        op.drop_column("backends", "api_key")