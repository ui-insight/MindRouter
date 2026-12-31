############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 100_server_key.py: Add the key MindRouter shows to an
#     inference server
#
############################################################

"""Add nodes.server_key.

Revision ID: 100
Revises: 099

MariaDB / OPS NOTES: `nodes` is tiny and the column is nullable, so this takes
no time and is safe while the old version runs. The new version needs it. The
downgrade deletes the keys: a server that asks for its key then refuses
MindRouter, so switch that off on the servers first.
"""

from alembic import op

revision = "100"
down_revision = "099"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE nodes ADD COLUMN IF NOT EXISTS server_key VARCHAR(100) NULL")


def downgrade() -> None:
    op.execute("ALTER TABLE nodes DROP COLUMN IF EXISTS server_key")
