############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 099_request_kinds.py: Record decision and extraction
#     requests as what they are, instead of as 'chat'.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Add the 'decision' and 'extract' modalities.

Revision ID: 099
Revises: 098

MariaDB / OPS NOTES (DDL here is NON-TRANSACTIONAL):

  1. `requests` is the largest table. This APPENDS two values to the end of its
     ENUM, so the column stays 1 byte and no row is rewritten.
     ALGORITHM=INSTANT, LOCK=NONE is requested explicitly. FALLBACK: if the
     server rejects INSTANT, re-run the statement without that clause.
  2. Safe while the old version runs: it never writes the new values. Running
     it twice does nothing.
  3. Requests made before the upgrade stay 'chat'.
  4. A version before 2.9.139 cannot READ the new values (the audit pages fail
     on such a row), so the downgrade writes 'chat' back. That reads the whole
     `requests` table, so allow a few minutes on a large one. It leaves the two
     values in the column's list, which is harmless: removing them would
     rebuild the table.
"""

from alembic import op

revision = "099"
down_revision = "098"
branch_labels = None
depends_on = None

# Spelled out in full: never rely on the ORM enum at migration time.
MODALITY = (
    "'chat','completion','embedding','multimodal','reranking','tts','stt',"
    "'image_generation','video_generation','mesh_generation','decision','extract'"
)


def upgrade() -> None:
    # Models never have the new values (these servers report none), but both
    # columns share one list in the application.
    for table, default in (("requests", ""), ("models", " DEFAULT 'chat'")):
        op.execute(
            f"ALTER TABLE {table} MODIFY COLUMN modality "
            f"ENUM({MODALITY}) NOT NULL{default}, ALGORITHM=INSTANT, LOCK=NONE"
        )


def downgrade() -> None:
    for table in ("requests", "models"):
        op.execute(f"UPDATE {table} SET modality = 'chat' WHERE modality IN ('decision', 'extract')")
