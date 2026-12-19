############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 094_add_model_modality_override.py: Admin modality
#     override on models — the escape hatch for image models
#     on engines whose discovery cannot tell (an Ollama
#     FLUX/Klein server advertises no image capability), so
#     the model routes to /v1/images/generations instead of
#     404-ing as "not found".
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Add the per-model modality_override column.

Revision ID: 094
Revises: 093

A single nullable ``modality_override`` column on ``models`` (the same
Modality ENUM as ``modality``). NULL keeps the discovery heuristic; a
non-NULL value wins in routing (``get_backends_with_model`` /
``get_model_backend_statuses``), so an admin can tag an Ollama-served image
model as ``image_generation`` and have it answer /v1/images/generations.

RE-RUNNABLE. MariaDB DDL is not transactional; the column is added only when
missing.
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
    if not _has_column(bind, "models", "modality_override"):
        # Same ENUM as models.modality (migration 065 widened it); spelled out
        # in full — never rely on the ORM enum at migration time.
        op.execute(
            "ALTER TABLE models ADD COLUMN modality_override ENUM("
            "'chat','completion','embedding','multimodal','reranking',"
            "'tts','stt','image_generation','video_generation','mesh_generation'"
            ") NULL"
        )


def downgrade() -> None:
    bind = op.get_bind()
    if _has_column(bind, "models", "modality_override"):
        op.drop_column("models", "modality_override")