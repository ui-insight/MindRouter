"""The database schema check (2.9.125): backend/app/db/schema_version.py.

Startup and /readyz compare the database's Alembic revision with this
release's migrations, and `python -m backend.app.bootstrap schema` reports it
for scripts. These tests run the classifier against the real migration
directory and the readers against stand-ins for the database.
"""

import ast
import asyncio
from pathlib import Path

import pytest

_APP = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def sv():
    from backend.app.db import schema_version

    return schema_version


def _head(sv):
    (head,) = sv.expected_heads()
    return head


def test_one_head_and_it_is_the_newest_migration(sv):
    """Two heads would mean a branched history that `upgrade head` cannot
    apply; the check reports a single expected revision."""
    versions = _APP / "db" / "migrations" / "versions"
    newest = max(p.name for p in versions.glob("*.py"))
    assert len(sv.expected_heads()) == 1
    assert f"_{_head(sv)}_" in newest


def test_current(sv):
    status = sv.classify([_head(sv)])
    assert status.state == "current" and status.ok
    assert _head(sv) in status.message()


def test_missing_when_nothing_is_recorded(sv):
    for found in ([], [""], [None]):
        status = sv.classify(found)
        assert status.state == "missing" and not status.ok
        assert "alembic upgrade head" in status.message()


def test_behind_counts_the_pending_migrations(sv):
    status = sv.classify(["001"])
    assert status.state == "behind"
    assert status.pending == len(list(sv._script().walk_revisions())) - 1
    assert "alembic upgrade head" in status.message() and "Back up" in status.message()


def test_ahead_when_the_revision_is_unknown(sv):
    """After rolling back to an older image, the database records a revision
    this release has never heard of."""
    status = sv.classify(["zzz_from_the_future"])
    assert status.state == "ahead"
    assert "newer release" in status.message()


def test_unknown_message_names_the_error(sv):
    status = sv.SchemaStatus("unknown", (), sv.expected_heads(), error="OperationalError: refused")
    assert "OperationalError: refused" in status.message()


def test_migrations_dir_does_not_depend_on_the_working_directory(sv):
    assert sv.MIGRATIONS_DIR.is_absolute()
    assert (sv.MIGRATIONS_DIR / "versions").is_dir()


# --- the async reader --------------------------------------------------------------


class _DriverError(Exception):
    def __init__(self, code, text):
        super().__init__(code, text)


class _WrappedError(Exception):
    """Shaped like sqlalchemy.exc.DBAPIError: the driver error on .orig."""

    def __init__(self, code, text):
        super().__init__(f"({code}) {text} [SQL: SELECT ...] [parameters: secret]")
        self.orig = _DriverError(code, text)


class _Engine:
    def __init__(self, rows=None, error=None, delay=0.0):
        self.rows, self.error, self.delay = rows or [], error, delay

    def connect(self):
        engine = self

        class _Conn:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def execute(self, statement):
                assert "alembic_version" in str(statement)
                if engine.delay:
                    await asyncio.sleep(engine.delay)
                if engine.error:
                    raise engine.error
                return [(r,) for r in engine.rows]

        return _Conn()


@pytest.mark.asyncio
async def test_async_reader_current(sv):
    status = await sv.check_schema(_Engine(rows=[_head(sv)]))
    assert status.state == "current"


@pytest.mark.asyncio
async def test_async_reader_missing_table_is_missing(sv):
    status = await sv.check_schema(_Engine(error=_WrappedError(1146, "Table 'alembic_version' doesn't exist")))
    assert status.state == "missing"


@pytest.mark.asyncio
async def test_async_reader_other_errors_are_unknown_without_sql_or_parameters(sv):
    status = await sv.check_schema(_Engine(error=_WrappedError(2003, "Can't connect to MySQL server")))
    assert status.state == "unknown"
    assert "Can't connect" in status.error
    assert "parameters" not in status.error and "secret" not in status.error


@pytest.mark.asyncio
async def test_async_reader_times_out(sv):
    status = await sv.check_schema(_Engine(rows=[_head(sv)], delay=1.0), timeout=0.05)
    assert status.state == "unknown" and "no answer" in status.error


def test_sync_reader_against_a_real_database(sv, tmp_path):
    """check_schema_sync over SQLAlchemy, with an alembic_version table."""
    from sqlalchemy import create_engine, text

    url = f"sqlite:///{tmp_path / 'db.sqlite'}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        conn.execute(text("INSERT INTO alembic_version VALUES (:v)"), {"v": _head(sv)})
    engine.dispose()
    assert sv.check_schema_sync(url).state == "current"


# --- wiring --------------------------------------------------------------------------


def test_startup_checks_the_schema_before_anything_queries_it():
    src = (_APP / "main.py").read_text()
    tree = ast.parse(src)
    lifespan = next(n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef) and n.name == "lifespan")
    body = ast.get_source_segment(src, lifespan)
    assert body.index("await check_schema()") < body.index("await init_registry()")
    assert body.index("await _run_migrations()") < body.index("await check_schema()")


def test_startup_logs_and_does_not_refuse_to_start():
    """A logged error, not a crash: a database without alembic_version but
    with tables (made some other way) must keep working as before."""
    src = (_APP / "main.py").read_text()
    lifespan = src[src.index("async def lifespan"):src.index("await init_registry()")]
    assert 'logger.error(f"schema_{_schema.state}"' in lifespan
    assert "raise" not in lifespan[lifespan.index("check_schema"):]
