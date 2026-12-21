"""Contract tests for the production stack (2.9.124).

docker-compose.prod.yml, .env.prod.example, nginx/nginx.conf and
deploy/DEPLOYMENT.md describe one installation, and the installer will write
.env from the example. These tests keep the four in agreement:

* settings come from .env (a legacy .env.prod is still read, and .env wins);
* every ${VARIABLE} the compose file uses is documented in the example, and
  every key in the example is something the app or the stack reads;
* every host directory the app mounts is handed to uid 1000 by storage-init;
* no mounts for the removed database encryption;
* the guide drives the production stack and migrates before starting the app.

The `docker compose config` scenarios run the real Compose interpolation and
are skipped where Docker Compose 2.24+ is not installed.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
COMPOSE_FILE = REPO / "docker-compose.prod.yml"
EXAMPLE_FILE = REPO / ".env.prod.example"
GUIDE_FILE = REPO / "deploy" / "DEPLOYMENT.md"
NGINX_FILE = REPO / "nginx" / "nginx.conf"

COMPOSE_TEXT = COMPOSE_FILE.read_text()
COMPOSE = yaml.safe_load(COMPOSE_TEXT)
SERVICES = COMPOSE["services"]
EXAMPLE = EXAMPLE_FILE.read_text()
GUIDE = GUIDE_FILE.read_text()

# Values Compose substitutes into the compose file. Compose reads them from
# the shell or .env, never from an env_file such as .env.prod.
_COMPOSE_CODE = "\n".join(line for line in COMPOSE_TEXT.splitlines() if not line.lstrip().startswith("#"))
COMPOSE_VARS = sorted(set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", _COMPOSE_CODE)))


def _example_value(key):
    m = re.search(rf"^{key}=(.*)$", EXAMPLE, re.M)
    assert m, f"{key} is not set in .env.prod.example"
    return m.group(1).strip()


def _bind_mounts(service):
    """(host source, container target) for each bind mount of a service."""
    mounts = []
    for entry in SERVICES[service].get("volumes", []):
        # The source may be ${VAR:-default}, which has a colon of its own.
        source, target = re.match(r"(\$\{[^}]*\}|[^:]+):([^:]+)", entry).groups()
        if source.startswith(("${", ".", "/")):
            mounts.append((source, target))
    return mounts


# --- settings files ------------------------------------------------------------


@pytest.mark.parametrize("name", [n for n, s in SERVICES.items() if "env_file" in s])
def test_env_file_is_dotenv_with_legacy_env_prod_first(name):
    """Compose applies env_files in order, so .env must come last to win."""
    files = SERVICES[name]["env_file"]
    assert files == [{"path": ".env.prod", "required": False}, {"path": ".env"}], name


def test_app_gets_settings_from_env_files():
    assert "env_file" in SERVICES["app"]


def test_redis_url_is_built_from_the_password():
    env = SERVICES["app"]["environment"]
    assert "REDIS_URL=redis://:${REDIS_PASSWORD:?set REDIS_PASSWORD in .env}@redis:6379/0" in env
    # One copy of the password: the example must not carry a second one that
    # could drift from the one redis-server is started with.
    assert not re.search(r"^REDIS_URL=", EXAMPLE, re.M)
    assert _example_value("REDIS_PASSWORD")


def test_run_migrations_defaults_to_false_from_env():
    assert "RUN_MIGRATIONS=${RUN_MIGRATIONS:-false}" in SERVICES["app"]["environment"]


def test_compose_file_is_selected_in_the_example():
    """A bare `docker compose` in the checkout would otherwise use
    docker-compose.yml, whose services have the same names, and replace the
    running production containers."""
    assert _example_value("COMPOSE_FILE") == "docker-compose.prod.yml"


@pytest.mark.parametrize("var", COMPOSE_VARS)
def test_every_compose_variable_is_documented_in_the_example(var):
    assert re.search(rf"^#?{var}=", EXAMPLE, re.M), (
        f"docker-compose.prod.yml uses ${{{var}}} but .env.prod.example does not mention it"
    )


def test_every_example_key_is_read_by_something():
    """No dead settings in the file the installer copies to .env."""
    from backend.app.settings import Settings

    fields = {name.upper() for name in Settings.model_fields}
    image_vars = {"MYSQL_ROOT_PASSWORD", "MYSQL_DATABASE", "MYSQL_USER", "MYSQL_PASSWORD"}
    keys = re.findall(r"^#?([A-Z][A-Z0-9_]*)=", EXAMPLE, re.M)
    unread = [
        k for k in keys
        if k not in fields and k not in COMPOSE_VARS and k not in image_vars
        and k not in {"COMPOSE_FILE", "COMPOSE_PROJECT_NAME"}
    ]
    assert not unread, f"keys nothing reads: {unread}"


def test_database_urls_match_the_mariadb_credentials():
    user, password, database = (
        _example_value("MYSQL_USER"), _example_value("MYSQL_PASSWORD"), _example_value("MYSQL_DATABASE")
    )
    archive_port = re.search(r"^port\s*=\s*(\d+)", (REPO / "mariadb" / "archive.cnf").read_text(), re.M).group(1)
    assert _example_value("DATABASE_URL") == f"mysql+pymysql://{user}:{password}@mariadb:3306/{database}"
    # The archive container is created from the same env file, so it has the
    # same user, password and database, and listens on archive.cnf's port.
    assert _example_value("ARCHIVE_DATABASE_URL") == (
        f"mysql+pymysql://{user}:{password}@mariadb-archive:{archive_port}/{database}"
    )


def test_example_data_directories_are_outside_the_checkout():
    """The guide clones into /opt/mindrouter; data kept inside the checkout is
    one `git clean` away from deletion."""
    for key in ("ARTIFACT_HOST_PATH", "CHAT_FILES_HOST_PATH", "VIDEO_HOST_PATH", "MESH_HOST_PATH", "LOG_HOST_PATH"):
        value = _example_value(key)
        assert value.startswith("/") and not value.startswith("/opt/mindrouter"), (key, value)


# --- storage ---------------------------------------------------------------------


def test_storage_init_prepares_every_app_directory():
    app = _bind_mounts("app")
    init = _bind_mounts("storage-init")
    assert sorted(init) == sorted(app), "storage-init must mount exactly the app's host directories"
    chowned = SERVICES["storage-init"]["command"].split()
    assert chowned[:2] == ["chown", "1000:1000"]
    assert sorted(chowned[2:]) == sorted(target for _, target in app)
    assert SERVICES["storage-init"]["user"] == "0:0"
    assert SERVICES["app"]["depends_on"]["storage-init"] == {"condition": "service_completed_successfully"}


def test_app_directory_defaults_are_the_pre_2_9_124_paths():
    """An install that never set *_HOST_PATH keeps its data where it was."""
    defaults = {target: source for source, target in _bind_mounts("app")}
    assert defaults["/data/artifacts"] == "${ARTIFACT_HOST_PATH:-/opt/mindrouter/artifacts}"
    assert defaults["/data/chat_files"] == "${CHAT_FILES_HOST_PATH:-/opt/mindrouter/chat_files}"
    assert defaults["/var/log/mindrouter"] == "${LOG_HOST_PATH:-/opt/mindrouter/logs}"


def test_generated_media_is_kept_on_the_host():
    """Videos and meshes were lost whenever the app container was recreated."""
    targets = {target for _, target in _bind_mounts("app")}
    assert {"/data/video", "/data/mesh"} <= targets


def test_legacy_default_directories_are_gitignored():
    """With the guide's checkout in /opt/mindrouter, the default directories
    sit inside it; git must never offer to add or clean them."""
    if not shutil.which("git") or not (REPO / ".git").exists():
        pytest.skip("git checkout not available")
    for name in ("artifacts", "chat_files", "video", "mesh", "logs"):
        result = subprocess.run(
            ["git", "check-ignore", "-q", "--no-index", f"{name}/x"], cwd=REPO, check=False
        )
        assert result.returncode == 0, f"{name}/ is not gitignored"


def test_databases_default_to_named_volumes():
    assert "${MARIADB_HOST_PATH:-mariadb_data}:/var/lib/mysql" in SERVICES["mariadb"]["volumes"]
    assert "${ARCHIVE_DB_HOST_PATH:-mariadb_archive_data}:/var/lib/mysql" in SERVICES["mariadb-archive"]["volumes"]


def test_no_mounts_for_the_removed_database_encryption():
    for name, service in SERVICES.items():
        for entry in service.get("volumes", []):
            assert "encryption" not in entry, (name, entry)


# --- processes, restarts, logs ------------------------------------------------------


def test_app_command_is_the_dockerfile_command_with_configurable_workers():
    dockerfile = (REPO / "Dockerfile").read_text()
    cmd = json.loads(re.search(r"^CMD (\[.*\])$", dockerfile, re.M).group(1))
    expected = list(cmd)
    expected[expected.index("--workers") + 1] = "${UVICORN_WORKERS:-2}"
    assert SERVICES["app"]["command"] == expected


def test_nginx_restarts_when_the_app_is_recreated():
    assert SERVICES["nginx"]["depends_on"]["app"] == {"condition": "service_healthy", "restart": True}


@pytest.mark.parametrize("name", list(SERVICES))
def test_every_service_rotates_its_logs(name):
    logging_cfg = SERVICES[name]["logging"]
    assert logging_cfg["driver"] == "json-file"
    assert logging_cfg["options"]["max-size"] and logging_cfg["options"]["max-file"]


def test_nginx_timeout_covers_the_worst_case_request():
    """Route wait (half of BACKEND_REQUEST_TIMEOUT) plus every retry, or one
    image job, must finish before nginx gives up on the connection."""
    from backend.app.settings import Settings

    f = Settings.model_fields
    worst = f["backend_request_timeout"].default / 2 + max(
        f["backend_retry_max_attempts"].default * f["backend_request_timeout_per_attempt"].default,
        f["backend_image_request_timeout"].default,
    )
    conf = NGINX_FILE.read_text()
    for directive in ("proxy_read_timeout", "proxy_send_timeout"):
        values = {int(v) for v in re.findall(rf"^\s*{directive}\s+(\d+)s;", conf, re.M)}
        assert values and min(values) > worst, (directive, values, worst)
        assert f"`{directive}` | `{min(values)}s`" in GUIDE, f"DEPLOYMENT.md does not show {directive}"


# --- the guide ----------------------------------------------------------------------


def test_guide_starts_from_the_production_example():
    assert "cp .env.prod.example .env" in GUIDE
    assert "chmod 600 .env" in GUIDE


def test_guide_compose_commands_name_the_production_stack():
    """A command without -f in a guide for this stack would act on
    docker-compose.yml's services, which have the same names."""
    bad, in_code = [], False
    for line in GUIDE.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if not in_code:
            continue  # prose may name a bare command to warn against it
        for match in re.finditer(r"docker compose ([\w-]+)", line):
            if match.group(1) not in ("-f", "version"):
                bad.append(line.strip())
    assert not bad, bad


def test_guide_migrates_before_starting_the_app():
    step7 = GUIDE[GUIDE.index("## Step 7: Build and Start"):GUIDE.index("## Step 8:")]
    migrate = step7.index("docker compose -f docker-compose.prod.yml run --rm app alembic upgrade head")
    start_all = step7.index("docker compose -f docker-compose.prod.yml up -d\n")
    databases = step7.index("docker compose -f docker-compose.prod.yml up -d --wait mariadb mariadb-archive redis")
    assert databases < migrate < start_all


def test_guide_covers_upgrading_existing_installs():
    section = GUIDE[GUIDE.index("## Upgrading an install from before 2.9.124"):GUIDE.index("## Troubleshooting")]
    for words in ("do not copy the `*_HOST_PATH` lines", "docker cp", "ARCHIVE_DATABASE_URL", "REDIS_URL"):
        assert words in section, words


# --- the app's log file ---------------------------------------------------------------


def test_unwritable_log_file_does_not_stop_startup(tmp_path, monkeypatch, capsys):
    """A root-owned or missing log directory used to crash every worker at
    import time; now the app logs to stdout and says why."""
    import logging
    from types import SimpleNamespace

    import structlog

    from backend.app import logging_config

    missing = tmp_path / "no-such-dir" / "app.log"
    monkeypatch.setattr(
        logging_config,
        "get_settings",
        lambda: SimpleNamespace(log_level="INFO", log_format="json", log_file=str(missing)),
    )
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_structlog = structlog.get_config()
    try:
        logging_config.setup_logging()
        assert all(not isinstance(h, logging.FileHandler) for h in root.handlers)
        out = capsys.readouterr().out
    finally:
        root.handlers, root.level = saved_handlers, saved_level
        structlog.configure(**saved_structlog)
    event = next(json.loads(line) for line in out.splitlines() if "log_file_unavailable" in line)
    assert event["log_file"] == str(missing)
    assert event["level"] == "error"


# --- real Compose interpolation ---------------------------------------------------------


def _compose_version():
    if not shutil.which("docker"):
        return None
    try:
        out = subprocess.run(
            ["docker", "compose", "version", "--short"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.match(r"v?(\d+)\.(\d+)", out.stdout.strip())
    return (int(m.group(1)), int(m.group(2))) if out.returncode == 0 and m else None


_VERSION = _compose_version()
needs_compose = pytest.mark.skipif(
    _VERSION is None or _VERSION < (2, 24), reason="needs Docker Compose 2.24 or later"
)

_BASE_ENV = "REDIS_PASSWORD=test-redis-password\nSECRET_KEY=" + "k" * 40 + "\n"


def _config(tmp_path, env=_BASE_ENV, env_prod=None, shell=None):
    shutil.copy(COMPOSE_FILE, tmp_path / "docker-compose.prod.yml")
    if env is not None:
        (tmp_path / ".env").write_text(env)
    if env_prod is not None:
        (tmp_path / ".env.prod").write_text(env_prod)
    # Only what docker needs: a variable from the developer's own shell
    # (REDIS_PASSWORD, COMPOSE_FILE, ...) must not leak into the scenario.
    run_env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG")}
    run_env.update(shell or {})
    return subprocess.run(
        ["docker", "compose", "-f", "docker-compose.prod.yml", "--project-directory", str(tmp_path),
         "config", "--format", "json"],
        cwd=tmp_path, env=run_env, capture_output=True, text=True, timeout=60, check=False,
    )


def _app(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)["services"]["app"]


@needs_compose
def test_compose_missing_redis_password_stops_with_a_clear_message(tmp_path):
    result = _config(tmp_path, env="SECRET_KEY=" + "k" * 40 + "\n")
    assert result.returncode != 0
    assert "set REDIS_PASSWORD in .env" in result.stderr


@needs_compose
def test_compose_works_without_a_legacy_env_prod(tmp_path):
    app = _app(_config(tmp_path))
    assert app["environment"]["REDIS_URL"] == "redis://:test-redis-password@redis:6379/0"
    assert app["environment"]["RUN_MIGRATIONS"] == "false"
    assert app["command"][app["command"].index("--workers") + 1] == "2"


@needs_compose
def test_compose_env_wins_over_legacy_env_prod(tmp_path):
    app = _app(_config(
        tmp_path,
        env=_BASE_ENV + "LOG_LEVEL=WARNING\n",
        env_prod="LOG_LEVEL=DEBUG\nAUDIT_LOG_PROMPTS=false\nREDIS_URL=redis://stale@redis:6379/0\nRUN_MIGRATIONS=1\n",
    ))
    env = app["environment"]
    assert env["LOG_LEVEL"] == "WARNING"
    assert env["AUDIT_LOG_PROMPTS"] == "false"  # a key only in .env.prod still arrives
    assert env["REDIS_URL"] == "redis://:test-redis-password@redis:6379/0"
    assert env["RUN_MIGRATIONS"] == "false"  # documented: never read from .env.prod


@needs_compose
def test_compose_reads_stack_values_from_env_and_the_shell(tmp_path):
    app = _app(_config(
        tmp_path,
        env=_BASE_ENV + "UVICORN_WORKERS=6\nARTIFACT_HOST_PATH=/srv/mr/artifacts\nRUN_MIGRATIONS=1\n",
    ))
    assert app["command"][app["command"].index("--workers") + 1] == "6"
    assert app["environment"]["RUN_MIGRATIONS"] == "1"
    sources = {v["target"]: v["source"] for v in app["volumes"]}
    assert sources["/data/artifacts"] == "/srv/mr/artifacts"
    assert sources["/data/video"] == "/opt/mindrouter/video"

    shell = _app(_config(tmp_path, shell={"RUN_MIGRATIONS": "1"}))
    assert shell["environment"]["RUN_MIGRATIONS"] == "1"


@needs_compose
def test_compose_ignores_host_paths_set_only_in_env_prod(tmp_path):
    """The upgrade notes warn about exactly this: a *_HOST_PATH in .env.prod
    never took effect, so the data is at the default path."""
    app = _app(_config(tmp_path, env_prod="ARTIFACT_HOST_PATH=/elsewhere\n"))
    sources = {v["target"]: v["source"] for v in app["volumes"]}
    assert sources["/data/artifacts"] == "/opt/mindrouter/artifacts"


@needs_compose
def test_compose_database_host_path_switches_to_a_bind_mount(tmp_path):
    default = json.loads(_config(tmp_path).stdout)["services"]["mariadb"]["volumes"]
    assert next(v for v in default if v["target"] == "/var/lib/mysql")["type"] == "volume"
    custom = _config(tmp_path, env=_BASE_ENV + "MARIADB_HOST_PATH=/srv/mr/db\n")
    assert custom.returncode == 0, custom.stderr
    vol = next(v for v in json.loads(custom.stdout)["services"]["mariadb"]["volumes"] if v["target"] == "/var/lib/mysql")
    assert (vol["type"], vol["source"]) == ("bind", "/srv/mr/db")
