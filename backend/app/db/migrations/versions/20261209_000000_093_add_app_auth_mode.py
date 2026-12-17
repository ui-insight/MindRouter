############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 093_add_app_auth_mode.py: How a registered application
#     authenticates its users at session time — forwarded
#     id_token (default) or the app's own Entra credential
#     with the user's object id (DefaultAzureCredential).
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""Per-app authentication mode for the registered-app session flow.

Revision ID: 093
Revises: 092

`apps.app_auth_mode` selects how the app proves WHOSE session it is
provisioning:

  * "id_token" (default) — the app forwards each user's Entra id_token and
    MindRouter verifies it in full. The original design (docs/registered-apps.md):
    a compromised app can only reach users who are actually signing in to it.

  * "app_credential" — the app authenticates ITSELF with its own Entra
    credential (DefaultAzureCredential: client secret, MSI, workload identity)
    and presents only the user's Entra object id. No user token is verified, so
    the app's provision credential becomes an impersonation primitive for oids
    unless the operator trusts the app by network/tenant boundary. This is what
    lets apps like open-webui — whose backends use azure-identity — integrate
    without becoming full OIDC clients of the tenant.

The column is a nullable-free additive addition with a server default, so
existing rows come back as "id_token" and no existing behaviour changes. The
mode is checked by the session endpoint; an app left on the default keeps the
original endpoint and its tests untouched.

RE-RUNNABLE. MariaDB DDL is not transactional: if the add-column failed under
a lock wait, the revision would stay at 092 and a plain re-run would die on
"Duplicate column". The column is therefore added only when missing.
"""

from alembic import op
import sqlalchemy as sa

revision = "093"
down_revision = "092"
branch_labels = None
depends_on = None


def _has_column(bind, table: str, column: str) -> bool:
    return column in {c["name"] for c in sa.inspect(bind).get_columns(table)}


def upgrade() -> None:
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


def downgrade() -> None:
    # Loses the mode distinction; every app reverts to the id_token flow.
    op.drop_column("apps", "app_auth_mode")