"""Migrations never drop a foreign key by a name the server chose (2.9.126).

A foreign key created without a name gets one from the server, and the
scheme changed: ``<table>_ibfk_<n>`` up to MariaDB 11, plain ``1``, ``2``,
... from MariaDB 12. Migrations 004 and 031 dropped keys by the old names,
so a new install on MariaDB 12 or later stopped at 004 (error 1091). They
now look the names up.

* the contract: every foreign key an upgrade drops by a literal name was
  created with that name by an upgrade at or before it (a downgrade that
  re-creates ``gpu_devices_ibfk_1`` by name does not count: a new install
  never runs it), and every key a downgrade drops was created by an upgrade;
* the lookups in 004 and 031 drop whatever names the server reports.

Production is unaffected by the change: a database past a revision never
runs it again.
"""

import ast
import importlib.util
import re
from pathlib import Path

import pytest

VERSIONS = Path(__file__).resolve().parents[2] / "db" / "migrations" / "versions"

_SQL_CREATE = re.compile(r"CONSTRAINT\s+`?(\w+)`?\s+FOREIGN\s+KEY", re.I)
_SQL_DROP = re.compile(r"DROP\s+FOREIGN\s+KEY\s+`?(\w+)`?", re.I)


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def _literal(node) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _keyword(node: ast.Call, name: str) -> str | None:
    return next((_literal(k.value) for k in node.keywords if k.arg == name), None)


def _fk_names(func: ast.FunctionDef) -> tuple[set[str], set[str]]:
    """(created, dropped) foreign-key names written as literals in a function."""
    created, dropped = set(), set()
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            name = _call_name(node)
            first = _literal(node.args[0]) if node.args else None
            if name == "create_foreign_key" and first:
                created.add(first)
            elif name in ("ForeignKeyConstraint", "ForeignKey") and _keyword(node, "name"):
                created.add(_keyword(node, "name"))
            elif name == "drop_constraint" and first and _keyword(node, "type_") == "foreignkey":
                dropped.add(first)
        elif text := _literal(node):
            created.update(_SQL_CREATE.findall(text))
            dropped.update(_SQL_DROP.findall(text))
    return created, dropped


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text())
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("upgrade", "downgrade")}


def fk_name_problems(versions: Path) -> list[str]:
    """Literal foreign-key drops that depend on a server-chosen name."""
    from alembic.script import ScriptDirectory

    script = ScriptDirectory(str(versions.parent))
    ordered = list(reversed(list(script.walk_revisions())))  # base first
    created_by_upgrades: set[str] = set()
    problems, downgrade_drops = [], []
    for rev in ordered:
        funcs = _functions(Path(rev.path))
        created, dropped = _fk_names(funcs["upgrade"])
        created_by_upgrades |= created
        problems += [f"{rev.revision} upgrade drops {n!r}" for n in sorted(dropped - created_by_upgrades)]
        if "downgrade" in funcs:
            downgrade_drops += [(rev.revision, n) for n in _fk_names(funcs["downgrade"])[1]]
    problems += [f"{r} downgrade drops {n!r}" for r, n in downgrade_drops if n not in created_by_upgrades]
    return problems


def test_no_migration_drops_a_foreign_key_by_a_server_chosen_name():
    assert fk_name_problems(VERSIONS) == []


def test_the_contract_sees_literal_drops_in_every_form(tmp_path):
    """The checker itself: Alembic calls and raw SQL, in upgrades and
    downgrades, and the downgrade-created name that must not count."""
    source = '''
from alembic import op
import sqlalchemy as sa
revision = "{rev}"
down_revision = {down}
def upgrade():
{up}
def downgrade():
{down_body}
'''
    migrations = [
        ("001", None, "    op.create_table('t', sa.Column('a', sa.Integer), sa.ForeignKeyConstraint(['a'], ['u.id']))\n"
                      "    op.create_foreign_key('fk_named', 't', 'u', ['a'], ['id'])",
         "    op.create_foreign_key('t_ibfk_1', 't', 'u', ['a'], ['id'])"),
        ("002", "'001'", "    op.drop_constraint('t_ibfk_1', 't', type_='foreignkey')\n"
                         "    op.drop_constraint('fk_named', 't', type_='foreignkey')\n"
                         "    op.execute('ALTER TABLE t DROP FOREIGN KEY `t_ibfk_2`')",
         "    op.drop_constraint('fk_never_created', 't', type_='foreignkey')"),
    ]
    versions = tmp_path / "versions"
    versions.mkdir()
    for rev, down, up, down_body in migrations:
        (versions / f"{rev}_m.py").write_text(source.format(rev=rev, down=down, up=up, down_body=down_body))
    assert fk_name_problems(versions) == [
        "002 upgrade drops 't_ibfk_1'",
        "002 upgrade drops 't_ibfk_2'",
        "002 downgrade drops 'fk_never_created'",
    ]


# --- the lookups ---------------------------------------------------------------------------------


def _load(filename: str):
    path = next(VERSIONS.glob(filename))
    spec = importlib.util.spec_from_file_location(f"_migration_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeOp:
    """Records operations; the connection answers with the given names."""

    def __init__(self, names):
        self.names, self.queries, self.calls = names, [], []

    def get_bind(self):
        op = self

        class _Result:
            def scalars(self):
                return self

            def all(self):
                return list(op.names)

        class _Conn:
            def execute(self, statement, params=None):
                op.queries.append((str(statement), params))
                return _Result()

        return _Conn()

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


@pytest.mark.parametrize("names", [["1"], ["gpu_devices_ibfk_1"], []])
def test_004_drops_the_keys_the_server_reports(monkeypatch, names):
    module = _load("*_004_add_nodes_table.py")
    fake = _FakeOp(names)
    monkeypatch.setattr(module, "op", fake)
    module._drop_foreign_keys("gpu_devices", "backend_id")
    (query, params), = fake.queries
    assert "information_schema.KEY_COLUMN_USAGE" in query and "REFERENCED_TABLE_NAME IS NOT NULL" in query
    assert params == {"table": "gpu_devices", "column": "backend_id"}
    assert fake.calls == [("drop_constraint", (n, "gpu_devices"), {"type_": "foreignkey"}) for n in names]


@pytest.mark.parametrize("names", [["1", "2", "3", "4"], [f"usage_ledger_ibfk_{i}" for i in range(1, 5)]])
def test_031_drops_the_keys_the_server_reports_then_the_table(monkeypatch, names):
    module = _load("*_031_drop_usage_ledger.py")
    fake = _FakeOp(names)
    monkeypatch.setattr(module, "op", fake)
    module.upgrade()
    (query, _params), = fake.queries
    assert "TABLE_NAME = 'usage_ledger'" in query and "CONSTRAINT_TYPE = 'FOREIGN KEY'" in query
    drops = [("drop_constraint", (n, "usage_ledger"), {"type_": "foreignkey"}) for n in names]
    assert fake.calls[: len(names)] == drops
    assert fake.calls[len(names)] == ("drop_table", ("usage_ledger",), {})
