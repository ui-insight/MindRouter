############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# schema_version.py: is the database schema at the revision this
# release's code expects?
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Compare the database's Alembic revision with this release's migrations.

The app used to start against a database of any age: a release whose
migrations had not been applied failed later, on the first query that touched
a new column, and a fresh database failed with "Table 'backends' doesn't
exist". Startup and ``/readyz`` now say which case it is, and
``python -m backend.app.bootstrap schema`` answers it for scripts.

States:

* ``current``: the database is at this release's head revision(s).
* ``behind``: it is at an older revision; ``alembic upgrade head`` is needed.
* ``missing``: no Alembic revision is recorded (a new, empty database).
* ``ahead``: it records a revision this release does not know, so a newer
  release migrated it (typically after rolling back to an older image).
* ``unknown``: the revision could not be read (database unreachable).
"""

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"

_VERSION_QUERY = "SELECT version_num FROM alembic_version"
_NO_SUCH_TABLE = 1146  # MySQL / MariaDB ER_NO_SUCH_TABLE

FIX_COMMAND = "alembic upgrade head"


@dataclass(frozen=True)
class SchemaStatus:
    state: str
    database: tuple[str, ...]
    expected: tuple[str, ...]
    pending: int | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.state == "current"

    def message(self) -> str:
        expected = ", ".join(self.expected)
        found = ", ".join(self.database)
        if self.state == "current":
            return f"The database schema is current (revision {expected})."
        if self.state == "missing":
            return (
                "The database has no MindRouter schema yet. Create it with "
                f"`{FIX_COMMAND}` before starting the app."
            )
        if self.state == "behind":
            pending = f" ({self.pending} migration{'s' if self.pending != 1 else ''} pending)" if self.pending else ""
            return (
                f"The database schema is at revision {found}; this release needs "
                f"{expected}{pending}. Back up the database, then run `{FIX_COMMAND}`."
            )
        if self.state == "ahead":
            return (
                f"The database is at revision {found}, which this release does not "
                f"know: a newer release migrated it. Run that release again, or "
                f"restore the backup taken before the upgrade."
            )
        return f"Could not read the database schema revision ({self.error})."


@lru_cache(maxsize=1)
def _script():
    from alembic.script import ScriptDirectory

    return ScriptDirectory(str(MIGRATIONS_DIR))


def expected_heads() -> tuple[str, ...]:
    """This release's head revision(s)."""
    return tuple(sorted(_script().get_heads()))


def classify(database_revisions: Iterable[str]) -> SchemaStatus:
    """Classify the revisions found in ``alembic_version``."""
    script = _script()
    heads = expected_heads()
    found = tuple(sorted({r for r in database_revisions if r}))
    if not found:
        return SchemaStatus("missing", found, heads)
    for revision in found:
        try:
            known = script.get_revision(revision)
        except Exception:
            known = None
        if known is None:
            return SchemaStatus("ahead", found, heads)
    if set(found) == set(heads):
        return SchemaStatus("current", found, heads)
    try:
        pending = len(list(script.iterate_revisions(heads, found)))
    except Exception:
        pending = None
    return SchemaStatus("behind", found, heads, pending=pending)


def _describe(exc: BaseException) -> str:
    """The error's type and driver message, never the SQL parameters."""
    orig = getattr(exc, "orig", None)
    args = getattr(orig, "args", None) or ()
    detail = args[1] if len(args) > 1 else (args[0] if args else "")
    text = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return text[:300]


def _is_missing_table(exc: BaseException) -> bool:
    args = getattr(getattr(exc, "orig", None), "args", None) or ()
    return bool(args) and args[0] == _NO_SUCH_TABLE


async def check_schema(engine=None, timeout: float = 15.0) -> SchemaStatus:
    """Read ``alembic_version`` over the app's async engine and classify it."""
    from sqlalchemy import text

    if engine is None:
        from backend.app.db.session import async_engine as engine

    async def _read():
        async with engine.connect() as conn:
            rows = await conn.execute(text(_VERSION_QUERY))
            return [row[0] for row in rows]

    try:
        revisions = await asyncio.wait_for(_read(), timeout)
    except TimeoutError:
        return SchemaStatus("unknown", (), expected_heads(), error=f"no answer within {timeout:g} s")
    except Exception as exc:
        if _is_missing_table(exc):
            return classify(())
        return SchemaStatus("unknown", (), expected_heads(), error=_describe(exc))
    return classify(revisions)


def check_schema_sync(database_url: str) -> SchemaStatus:
    """The same check over a short-lived synchronous connection (for the CLI)."""
    from sqlalchemy import create_engine, text

    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            revisions = [row[0] for row in conn.execute(text(_VERSION_QUERY))]
    except Exception as exc:
        if _is_missing_table(exc):
            return classify(())
        return SchemaStatus("unknown", (), expected_heads(), error=_describe(exc))
    finally:
        engine.dispose()
    return classify(revisions)
