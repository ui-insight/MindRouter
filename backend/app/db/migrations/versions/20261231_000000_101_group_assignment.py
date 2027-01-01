############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 101_group_assignment.py: Remember who chose each person's group
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Add who chose a person's group, and what Entra last answered, to users.

Revision ID: 101
Revises: 100

What changes for people: nothing. Nobody is moved, and until an administrator
changes Admin > Groups the new columns are only written, never acted on.

  pinned_group_id       the group an administrator chose for this person. Kept
                        apart from group_id, so that it survives a time in
                        which only Entra decides. No foreign key: a missing
                        group means "no choice", and crud.delete_group clears it.
  group_set_by          admin, rule, job_title or default; NULL = not recorded
  group_set_at          when
  directory_matches     the rules that fitted when Entra was last asked
  directory_checked_at  when that was

People an administrator placed BEFORE this release carry no mark, and a rule
would move them without anyone noticing. So they are marked here, from two
signs: the admin audit log has an entry that put them into the group they are
in, or they are in a group that is never given automatically. That can mark a
few people too many (older entries do not say what the group was before). They
then stay where they are, which an administrator can see and undo; the other
mistake would go unseen.

MariaDB / OPS NOTES: trailing NULLable columns, so the ALTER takes no time and
is safe while the old version runs. RE-RUNNABLE: only unmarked people are
marked. Going back: the old code ignores the columns, but choices made with it
are not marked; run `alembic downgrade 100` and `upgrade head` when returning to
this release and they are found in the audit log again. The downgrade deletes the marks and
keeps everybody's group.
"""

import os

import sqlalchemy as sa
from alembic import op

revision = "101"
down_revision = "100"
branch_labels = None
depends_on = None

COLUMNS = (
    ("pinned_group_id", "INT NULL"),
    ("group_set_by", "VARCHAR(20) NULL"),
    ("group_set_at", "DATETIME NULL"),
    ("directory_matches", "JSON NULL"),
    ("directory_checked_at", "DATETIME NULL"),
)

# What sign-in gives without an administrator: the job-title groups and each
# provider's default group.
JOB_TITLE_GROUPS = ("students", "faculty", "staff")
DEFAULT_GROUP_SETTINGS = (
    "AZURE_AD_DEFAULT_GROUP", "GOOGLE_SSO_DEFAULT_GROUP", "OIDC_SSO_DEFAULT_GROUP", "SAML_DEFAULT_GROUP",
)


def upgrade() -> None:
    op.execute("ALTER TABLE users " + ", ".join(f"ADD COLUMN IF NOT EXISTS {name} {kind}" for name, kind in COLUMNS))

    automatic = sorted({*JOB_TITLE_GROUPS, "other", *(os.environ.get(s) or "other" for s in DEFAULT_GROUP_SETTINGS)})
    op.get_bind().execute(
        sa.text(
            "UPDATE users u JOIN `groups` g ON g.id = u.group_id "
            "SET u.pinned_group_id = u.group_id, u.group_set_by = 'admin' "
            "WHERE u.group_set_by IS NULL AND g.name NOT IN :automatic"
        ).bindparams(sa.bindparam("automatic", expanding=True)),
        {"automatic": automatic},
    )
    # Compared as text: an entry without a number in it then simply does not
    # match, where a CAST would stop the UPDATE in strict mode.
    op.execute(
        "UPDATE users u JOIN ("
        "  SELECT DISTINCT entity_id AS user_id, JSON_VALUE(after_value, '$.group_id') AS group_id"
        "  FROM admin_audit_log"
        "  WHERE entity_type = 'user' AND action IN ('user.create', 'user.edit', 'user.update')"
        "    AND JSON_VALUE(after_value, '$.group_id') IS NOT NULL"
        "    AND (action = 'user.create' OR JSON_VALUE(before_value, '$.group_id') IS NULL"
        "         OR JSON_VALUE(before_value, '$.group_id') <> JSON_VALUE(after_value, '$.group_id'))"
        ") placed ON placed.user_id = CONCAT(u.id, '') AND placed.group_id = CONCAT(u.group_id, '') "
        "SET u.pinned_group_id = u.group_id, u.group_set_by = 'admin' "
        "WHERE u.group_set_by IS NULL"
    )


def downgrade() -> None:
    op.execute("ALTER TABLE users " + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name, _ in COLUMNS))
