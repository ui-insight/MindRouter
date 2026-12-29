############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# 098_rpm_limit_inheritance.py: Let a group, and a person,
#     inherit their aggregate requests-per-minute limit instead of
#     carrying a copy of it.
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Add quotas.rpm_limit_override; make groups.rpm_limit nullable.

Revision ID: 098
Revises: 092

(093-097 are claimed by other open pull requests. Whichever merges second
only has to change its ``down_revision``.)

What changes for people: nothing. Every group keeps its number, and a person
whose copied limit differs from their group's keeps it as their own limit.

MariaDB / OPS NOTES (DDL here is NON-TRANSACTIONAL):

  1. `quotas` has one row per user; a trailing NULLable column is an instant
     metadata change, so ALGORITHM=INSTANT, LOCK=NONE is requested. FALLBACK:
     if the server rejects INSTANT, re-run without the ALGORITHM/LOCK clause.
  2. `groups` has a handful of rows, so its MODIFY needs no such care.
  3. `quotas.rpm_limit` STAYS, unread. The previous release reads it on every
     request, so this migration can run before the restart. Drop it in a later
     release.
  4. TO ROLL BACK (deploy/DEPLOYMENT.md has the commands), stop the app, run
     `alembic downgrade 092` with THIS release's image, then start the old one. The old code also runs without the
     downgrade, but on limits nobody has updated since: accounts created
     meanwhile get 30 and later changes are ignored. In a group left on the
     default (NULL), new members get 30 and people moved in keep their old
     number.
  5. Someone without a quota row had no RPM limit and now gets their group's.
     Every way of creating an account adds one, so expect none:
     SELECT COUNT(*) FROM users u LEFT JOIN quotas q ON q.user_id = u.id
     WHERE q.id IS NULL AND u.deleted_at IS NULL;
  6. RE-RUNNABLE: if the UPDATE fails (a lock wait under live traffic), run
     `alembic upgrade head` again.
"""

from alembic import op

revision = "098"
down_revision = "092"
branch_labels = None
depends_on = None

# core/rpm_limits.py BUILTIN_DEFAULT_RPM, spelled out: a migration must not
# change meaning when the code does.
FALLBACK_DEFAULT_RPM = 60


def upgrade() -> None:
    op.execute(
        "ALTER TABLE quotas ADD COLUMN IF NOT EXISTS rpm_limit_override INT NULL, "
        "ALGORITHM=INSTANT, LOCK=NONE"
    )
    op.execute(
        "UPDATE quotas q JOIN users u ON u.id = q.user_id "
        "JOIN `groups` g ON g.id = u.group_id "
        "SET q.rpm_limit_override = q.rpm_limit "
        "WHERE q.rpm_limit <> g.rpm_limit"
    )
    op.execute("ALTER TABLE `groups` MODIFY COLUMN rpm_limit INT NULL DEFAULT NULL")


def downgrade() -> None:
    # A group on the MindRouter-wide default gets that number written in.
    stored = op.get_bind().exec_driver_sql(
        "SELECT value FROM app_config WHERE `key` = 'rate_limits.default_rpm'"
    ).scalar()
    default = int(stored) if stored is not None and str(stored).isdigit() else FALLBACK_DEFAULT_RPM
    op.execute(f"UPDATE `groups` SET rpm_limit = {default} WHERE rpm_limit IS NULL")
    op.execute("ALTER TABLE `groups` MODIFY COLUMN rpm_limit INT NOT NULL DEFAULT 30")
    op.execute(
        "UPDATE quotas q JOIN users u ON u.id = q.user_id "
        "JOIN `groups` g ON g.id = u.group_id "
        "SET q.rpm_limit = COALESCE(q.rpm_limit_override, g.rpm_limit)"
    )
    op.execute("ALTER TABLE quotas DROP COLUMN rpm_limit_override")
