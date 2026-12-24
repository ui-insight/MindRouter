"""MariaDB version and collation contract (2.9.127).

* The production stack (new installs) pins one tested long-term release for
  both databases, finishes upgrades itself (MARIADB_AUTO_UPGRADE) and gives
  MariaDB time to shut down cleanly; MARIADB_IMAGE_TAG overrides the tag.
* The maintainers' stack (docker-compose.yml) keeps resolving to 11.2 until
  its planned maintenance: changing its tag would upgrade the maintainers'
  production databases at the next ``up -d app``, which also recreates
  changed dependencies. Moving it is a deliberate change to this test.
* Collation: tables take their database's default collation, set from
  ``collation_server`` when the database is created. MariaDB 11.5+ defaults
  to utf8mb4_uca1400_ai_ci, which cannot be compared with the existing
  utf8mb4_unicode_ci tables (error 1267), so both config files and the init
  script pin utf8mb4_unicode_ci, and no DDL names a charset without a
  collation (on 12.3 ``DEFAULT CHARSET=utf8mb4`` alone means uca1400).

Verified outside the suite with official images and the real config files:
fresh installs on 11.2 and 12.3 give identical schemas (foreign-key names
aside), and an in-place 11.2 -> 12.3 upgrade of a populated database comes
up current, with new tables in utf8mb4_unicode_ci.
"""

import ast
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
PINNED = "12.3"        # the tested long-term release for new installs
MAINTAINERS = "11.2"   # until the maintainers' planned upgrade
COLLATION = "utf8mb4_unicode_ci"
DATABASES = ("mariadb", "mariadb-archive")


def _services(name):
    return yaml.safe_load((REPO / name).read_text())["services"]


def _environment(service):
    env = service.get("environment", {})
    if isinstance(env, list):
        env = dict(item.split("=", 1) for item in env)
    return env


# --- the production stack ---------------------------------------------------------------------


@pytest.mark.parametrize("name", DATABASES)
def test_production_stack_pins_the_tested_release(name):
    assert _services("docker-compose.prod.yml")[name]["image"] == f"mariadb:${{MARIADB_IMAGE_TAG:-{PINNED}}}"


def test_pinned_release_is_an_explicit_version():
    """Not latest, lts or a rolling major: a new install gets the version
    that was tested, until a release moves the pin."""
    assert re.fullmatch(r"\d+\.\d+", PINNED)


@pytest.mark.parametrize("name", DATABASES)
def test_production_stack_finishes_upgrades_itself(name):
    assert str(_environment(_services("docker-compose.prod.yml")[name]).get("MARIADB_AUTO_UPGRADE")) == "1"


@pytest.mark.parametrize("name", DATABASES)
def test_production_databases_get_time_to_shut_down_cleanly(name):
    grace = _services("docker-compose.prod.yml")[name].get("stop_grace_period", "10s")
    m = re.fullmatch(r"(\d+)([sm])", grace)
    assert m and int(m.group(1)) * (60 if m.group(2) == "m" else 1) >= 120


def test_example_and_guide_name_the_pinned_release():
    example = (REPO / ".env.prod.example").read_text()
    assert f"#MARIADB_IMAGE_TAG={PINNED}\n" in example
    guide = (REPO / "deploy" / "DEPLOYMENT.md").read_text()
    section = guide[guide.index("### Upgrading MariaDB"):guide.index("## Upgrading an install from before 2.9.127")]
    assert f"for both databases: {PINNED}" in section
    assert "stop -t 300 mariadb mariadb-archive" in section  # clean shutdown before the new version
    assert "Back up both databases" in section


# --- the maintainers' stack ---------------------------------------------------------------------


@pytest.mark.parametrize("name", DATABASES)
def test_maintainers_stack_keeps_its_version_by_default(name):
    assert _services("docker-compose.yml")[name]["image"] == f"mariadb:${{MARIADB_IMAGE_TAG:-{MAINTAINERS}}}"


@pytest.mark.parametrize("name", DATABASES)
def test_maintainers_stack_databases_are_otherwise_unchanged(name):
    """Any other change to these services (an added environment variable,
    a grace period) would also recreate the maintainers' production
    databases at the next app deploy."""
    service = _services("docker-compose.yml")[name]
    assert "MARIADB_AUTO_UPGRADE" not in _environment(service)
    assert "stop_grace_period" not in service


# --- collation ------------------------------------------------------------------------------------


@pytest.mark.parametrize("cnf", ["custom.cnf", "archive.cnf"])
def test_config_files_pin_the_collation(cnf):
    text = (REPO / "mariadb" / cnf).read_text()
    assert re.search(r"^character_set_server = utf8mb4$", text, re.M)
    assert re.search(rf"^collation_server = {COLLATION}$", text, re.M)


def test_init_script_creates_the_database_with_the_same_collation():
    text = (REPO / "scripts" / "init_db.sql").read_text()
    assert re.search(rf"CHARACTER SET utf8mb4\s+COLLATE {COLLATION}", text)


_CHARSET = re.compile(r"\b(?:CHARSET|CHARACTER\s+SET)\s*=?\s*utf8mb4\b", re.I)
_COLLATE = re.compile(r"\bCOLLATE\s*=?\s*(\w+)", re.I)
_ALLOWED = {COLLATION, "utf8mb4_bin"}


def collation_problems(paths):
    """DDL that names a charset without a collation, or another collation."""
    problems = []
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            where = f"{path.name}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if _CHARSET.search(node.value) and not _COLLATE.search(node.value):
                    problems.append(f"{where} charset without a collation")
                problems += [f"{where} collation {c}" for c in _COLLATE.findall(node.value) if c not in _ALLOWED]
            elif isinstance(node, ast.Call):
                kw = {k.arg: k.value for k in node.keywords}
                if "mysql_charset" in kw and "mysql_collate" not in kw:
                    problems.append(f"{where} mysql_charset without mysql_collate")
                for key in ("mysql_collate", "collation"):
                    value = kw.get(key)
                    if isinstance(value, ast.Constant) and value.value not in _ALLOWED:
                        problems.append(f"{where} collation {value.value}")
    return sorted(problems, key=lambda p: (p.split(":")[0], int(p.split(":")[1].split()[0])))


def _code_files():
    app = REPO / "backend" / "app"
    return sorted(p for p in app.rglob("*.py") if "tests" not in p.relative_to(app).parts)


def test_no_ddl_names_a_charset_without_the_collation():
    assert collation_problems(_code_files()) == []


def test_the_collation_check_sees_each_form(tmp_path):
    sample = tmp_path / "m.py"
    sample.write_text(
        "op.execute('CREATE TABLE a (x INT) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4')\n"
        "op.execute('CREATE TABLE b (x INT) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci')\n"
        "op.execute('ALTER TABLE c CONVERT TO CHARACTER SET utf8mb4 COLLATE utf8mb4_uca1400_ai_ci')\n"
        "op.create_table('d', mysql_charset='utf8mb4')\n"
        "sa.Column('e', sa.String(10, collation='utf8mb4_general_ci'))\n"
        "headers = {'Content-Type': 'text/html; charset=utf-8'}\n"
    )
    assert collation_problems([sample]) == [
        "m.py:1 charset without a collation",
        "m.py:3 collation utf8mb4_uca1400_ai_ci",
        "m.py:4 mysql_charset without mysql_collate",
        "m.py:5 collation utf8mb4_general_ci",
    ]


# --- real Compose interpolation ---------------------------------------------------------------


def _compose_ok():
    if not shutil.which("docker"):
        return False
    try:
        out = subprocess.run(["docker", "compose", "version", "--short"], capture_output=True, text=True,
                             timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    m = re.match(r"v?(\d+)\.(\d+)", out.stdout.strip())
    return out.returncode == 0 and bool(m) and (int(m.group(1)), int(m.group(2))) >= (2, 24)


needs_compose = pytest.mark.skipif(not _compose_ok(), reason="needs Docker Compose 2.24 or later")


def _resolved(tmp_path, compose, env):
    shutil.copy(REPO / compose, tmp_path / compose)
    (tmp_path / ".env").write_text("REDIS_PASSWORD=test-redis-password\n" + env)
    run_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG")}
    out = subprocess.run(["docker", "compose", "-f", compose, "--project-directory", str(tmp_path), "config",
                          "--format", "json"], cwd=tmp_path, env=run_env, capture_output=True, text=True,
                         timeout=60, check=False)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)["services"]


@needs_compose
@pytest.mark.parametrize("compose,env,image", [
    ("docker-compose.prod.yml", "", f"mariadb:{PINNED}"),
    ("docker-compose.prod.yml", "MARIADB_IMAGE_TAG=11.2\n", "mariadb:11.2"),
    ("docker-compose.yml", "", f"mariadb:{MAINTAINERS}"),
    ("docker-compose.yml", f"MARIADB_IMAGE_TAG={PINNED}\n", f"mariadb:{PINNED}"),
])
def test_both_databases_resolve_to_one_version(tmp_path, compose, env, image):
    services = _resolved(tmp_path, compose, env)
    assert [services[name]["image"] for name in DATABASES] == [image, image]
