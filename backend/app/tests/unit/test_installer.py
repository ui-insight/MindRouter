"""install.sh: the settings it writes, the order it runs things in, and what
it refuses to do.

The installer runs for real (bash, git, openssl) against a fake ``docker``
that records every call and answers like Docker and Compose would, plus
stand-ins for curl, sudo, ss, df and getent (installer_host.py). Nothing here
builds an image or starts a container; an install on a real host is in
TESTING.md. What it asks at a terminal is in test_installer_dialog.py.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

import pytest
import yaml

from backend.app.tests.unit.installer_host import HOST, REPO, VERSION, Host, copy_back
from backend.app.tests.unit.installer_host import make_cert as _make_cert
from backend.app.tests.unit.installer_host import mode as _mode
from backend.app.tests.unit.installer_host import next_version as _next_version
from backend.app.tests.unit.installer_host import shell as _shell

INSTALLER = REPO / "install.sh"
EXAMPLE_TEXT = (REPO / ".env.prod.example").read_text()
COMPOSE_TEXT = (REPO / "docker-compose.prod.yml").read_text()

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("openssl") is None,
                                reason="needs git and openssl")


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


@pytest.fixture(scope="module")
def _installed(tmp_path_factory):
    host = Host(tmp_path_factory.mktemp("running"))
    host.install()
    return host, copy_back(tmp_path_factory, host)


@pytest.fixture
def running(_installed):
    """A running install, shared and put back after each test."""
    host, back = _installed
    back()
    return host


# --- the tables in install.sh agree with the stack ---------------------------------

def _table():
    text = INSTALLER.read_text()
    body = text.split("# BEGIN SETTINGS TABLE\n", 1)[1].split("# END SETTINGS TABLE", 1)[0]
    return [line.split() for line in body.splitlines() if line.strip()]


_CODE = "\n".join(line for line in COMPOSE_TEXT.splitlines() if not line.lstrip().startswith("#"))
COMPOSE_VARS = set(re.findall(r"\$\{([A-Z][A-Z0-9_]*)", _CODE))
EXAMPLE_KEYS = set(re.findall(r"^#?([A-Z][A-Z0-9_]*)=", EXAMPLE_TEXT, re.M))


def test_settings_table_lists_every_setting_once():
    keys = [row[0] for row in _table()]
    assert len(keys) == len(set(keys)), "a key is listed twice"
    assert set(keys) == EXAMPLE_KEYS | COMPOSE_VARS, (
        f"missing: {sorted((EXAMPLE_KEYS | COMPOSE_VARS) - set(keys))}; "
        f"not a setting: {sorted(set(keys) - EXAMPLE_KEYS - COMPOSE_VARS)}"
    )


def test_settings_table_classes_are_known():
    rules = {"url", "cors", "azure_redirect", "db_url", "archive_db_url"}
    for row in _table():
        cls = row[1]
        assert cls in {"fixed", "asked", "generated", "derived", "default", "project", "never"}, row
        if cls == "derived":
            assert row[2] in rules or row[2].startswith("path:"), row
        if cls == "fixed":
            assert len(row) == 3, row


def test_every_secret_in_the_example_is_generated():
    """A CHANGE_THIS value left in .env would be a known password."""
    placeholders = set(re.findall(r"^([A-Z][A-Z0-9_]*)=CHANGE_THIS", EXAMPLE_TEXT, re.M))
    classes = {row[0]: row[1] for row in _table()}
    for key in placeholders:
        assert classes[key] in {"generated", "derived"}, key


def test_mount_table_matches_the_compose_file():
    text = INSTALLER.read_text()
    body = re.search(r"mount_table\(\) \{\n  cat <<'EOF'\n(.*?)\nEOF", text, re.S).group(1)
    rows = {(svc, target): (var, default) for svc, target, var, default in (line.split() for line in body.splitlines())}
    services = yaml.safe_load(COMPOSE_TEXT)["services"]
    found = {}
    for svc in ("app", "mariadb", "mariadb-archive"):
        for volume in services[svc].get("volumes", []):
            m = re.match(r"^\$\{([A-Z_]+):-([^}]+)\}:([^:]+)", volume)
            if m:
                default = m.group(2) if m.group(2).startswith("/") else "volume:" + m.group(2)
                found[(svc, m.group(3))] = (m.group(1), default)
    assert rows == found


def test_installer_and_banner_pass_shellcheck():
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck is not installed")
    result = subprocess.run(["shellcheck", "-x", "install.sh", "deploy/install/banner.sh"], cwd=REPO,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


def test_installer_is_executable_and_parses():
    assert os.access(INSTALLER, os.X_OK)
    assert subprocess.run(["bash", "-n", str(INSTALLER)]).returncode == 0


# --- what scripts rely on --------------------------------------------------------------

def test_an_answers_file_with_every_name_gives_the_same_settings_and_fields(host):
    """For automation: the keys in .env and the fields of --json stay as they are."""
    cert, key = _make_cert(host, "site")
    host.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(key), MR_INSTALL_LIBREOFFICE="yes",
                       MR_INSTALL_ADMIN_PASSWORD="'correct # horse'", MR_INSTALL_ADMIN_EMAIL="ops@mindrouter-test.edu",
                       MR_INSTALL_ADOPT="yes")
    summary = json.loads(host.install("--json").stdout)
    written = {row[0] for row in _table() if row[1] in {"fixed", "project", "asked", "generated", "derived"}}
    in_example = set(re.findall(r"^([A-Z][A-Z0-9_]*)=", EXAMPLE_TEXT, re.M))
    assert set(host.env_values()) == written | in_example
    assert set(summary) == {"status", "mode", "version", "url", "certificate", "libreoffice", "data_dir",
                            "admin_api_key_file", "admin_username"}  # admin_password only when it was generated
    assert (summary["status"], summary["mode"], summary["certificate"]) == ("ok", "install", "provided")
    assert summary["libreoffice"] is True and summary["data_dir"] == str(host.data)
    assert host.state["admin_password"] == "correct # horse"
    assert any("--email ops@mindrouter-test.edu" in c for c in host.compose_calls())


def test_an_upgrade_at_a_terminal_with_yes_asks_nothing(host):
    host.install()
    new = _next_version(VERSION)
    host.release(new)
    dialog = host.dialog("--yes")
    assert dialog.end() == 0, dialog.out
    assert host.state_values()["INSTALLED_VERSION"] == new


@pytest.mark.parametrize("installed", [False, True])
def test_piped_answers_are_refused(host, installed):
    """Questions are only for a terminal; "yes | ./install.sh" changes nothing."""
    if installed:
        host.install()
        host.release(_next_version(VERSION))
    (host.tmp / "typed").write_text("yes\n" * 20)
    with open(host.tmp / "typed") as typed:
        result = host.run(interactive=True, stdin=typed)
    assert result.returncode == 2 and "--non-interactive" in result.stderr
    assert (host.repo / ".env").exists() == installed
    assert host.git("rev-parse", "HEAD") == host.git("rev-parse", f"v{VERSION}^{{commit}}")


# --- helpers ---------------------------------------------------------------------------

def test_env_set_replaces_uncomments_or_appends(host):
    f = host.tmp / "e.env"
    f.write_text("A=1\n#B=example\nA=2\n")
    f.chmod(0o644)
    result = _shell(host, f'env_set "{f}" A 3; env_set "{f}" B 4; env_set "{f}" C "x y"; env_get "{f}" A')
    assert result.stdout == "3"
    assert f.read_text() == "A=1\nB=4\nA=3\nC=x y\n"
    assert _mode(f) == 0o600


def test_env_set_writes_several_keys_in_one_move(host):
    f = host.tmp / "e.env"
    f.write_text("A=1\n#B=example\n")
    result = _shell(host, f'mv() {{ echo moved; command mv "$@"; }}; env_set "{f}" B "x y" A 2 C "[\\"z\\"]" A 3')
    assert result.stdout == "moved\n" and f.read_text() == 'A=3\nB=x y\nC=["z"]\n'
    assert not (host.tmp / "e.env.tmp").exists()


@pytest.mark.parametrize("value,written", [
    ("plain-1.2~_x:/@+=,", "plain-1.2~_x:/@+=,"), ("", ""),
    ("q~8Q$HOME #no-comment", "'q~8Q$HOME #no-comment'"), ('say "hi"', "'say \"hi\"'"), ("50%*", "'50%*'"),
    ("it's", None), ("back\\slash", None), ("two\nlines", None),
])
def test_unusual_values_are_quoted_for_env(host, value, written):
    """Compose replaces $NAME and cuts at ' #' in a value without quotes."""
    result = _shell(host, 'env_quote "$VALUE" || echo refused', env={"VALUE": value})
    assert result.stdout == ("refused\n" if written is None else written)
    if written:
        (host.repo / ".env").write_text(f"KEY={written}\n")
        assert _shell(host, "env_value KEY").stdout == value


def test_values_written_by_hand_are_read_as_compose_reads_them(host):
    values = [("https://idp.edu/main   # no slash at the end", "https://idp.edu/main"), ("   # no value", "# no value"),
              (" two words \r", "two words"), ("a#b", "a#b"), ("a\t#b", "a\t#b"), ("'a #b'  # it's new", "a #b"), ('" a "', " a "), ('""  # "x"', "")]
    (host.repo / ".env").write_text("".join(f"KEY{n}={raw}\n" for n, (raw, _) in enumerate(values)))
    result = _shell(host, "; ".join(f'echo "[$(env_value KEY{n})]"' for n in range(len(values))))
    assert result.stdout.splitlines() == [f"[{value}]" for _, value in values]
    (host.repo / ".env").write_text("INSTALL_LIBREOFFICE=true   # for Word files\nCOMPOSE_PROJECT_NAME=old   # as before\n")
    assert _shell(host, 'load_state_answers; echo "$LIBREOFFICE $PROJECT"').stdout == "true old\n"


def test_a_full_disk_does_not_empty_the_state(host):
    """Here files can be made and moved, but nothing can be written into them."""
    state = host.repo / ".install-state"
    state.write_text("HOSTNAME=gateway\nUNDO_DIR=/saved\n")
    result = _shell(host, "trap '' XFSZ; ulimit -f 0; state_set UNDO_DIR '' || echo refused")
    assert result.stdout == "refused\n" and state.read_text() == "HOSTNAME=gateway\nUNDO_DIR=/saved\n"


def test_version_comparison(host):
    script = "; ".join(f"ver_ge {a} {b} && echo y || echo n" for a, b in
                       [("2.9.128", "2.9.128"), ("2.9.129", "2.9.128"), ("2.10.0", "2.9.200"),
                        ("2.9.99", "2.9.100"), ("2.24", "2.24.0"), ("5.0.2", "2.24")])
    assert _shell(host, script).stdout.split() == ["y", "y", "y", "n", "y", "y"]


@pytest.mark.parametrize("name,good", [
    ("mindrouter.your-site.edu", True), ("gw.research.example-univ.org", True), ("10.1.2.3", True),
    ("mindrouter.example.edu", False), ("example.com", False), ("localhost", False),
    ("box.localdomain", False), ("gateway", False), ("bad_name.edu", False), ("-x.edu", False),
])
def test_hostname_rules(host, name, good):
    result = _shell(host, f'valid_hostname "{name}" && echo y || echo n')
    assert result.stdout.strip() == ("y" if good else "n")


def test_answers_are_read_not_executed(host):
    marker = host.tmp / "ran"
    host.answers.write_text(f'MR_INSTALL_HOSTNAME="{HOST}"\nMR_INSTALL_DATA_DIR=$(touch {marker})\n')
    result = _shell(host, f'ANSWERS_FILE="{host.answers}"; answer HOSTNAME; echo; answer DATA_DIR')
    assert result.stdout.splitlines() == [HOST, f"$(touch {marker})"]
    assert not marker.exists()


@pytest.mark.parametrize("line, value", [
    ("X=", ""),
    ("X=   # blank or missing: generated", ""),
    ("X=\t# a tab before the comment", ""),
    ("X=yes    # take over", "yes"),
    ("X= yes \r", "yes"),
    ("X=a#b", "a#b"),
    ("X=\"a #b\"", "a #b"),
    ("X=' a '", " a "),
    ("X=two words", "two words"),
    ('X="/srv/data"   # a comment', "/srv/data"),
    ('X=""   # blank means "generated"', ""),
    ("X=''  # don't use ''", ""),
    ('X="a #b"   # was "c"\r', "a #b"),
    ('X="a #b" ', "a #b"),
    ("X='say \"hi\"'", 'say "hi"'),
    ('X="a"b"', 'a"b'),
])
def test_comments_and_spaces_in_the_answers_file(host, line, value):
    """As in .env. A comment behind a blank password used to become the password."""
    host.answers.write_text("MR_INSTALL_" + line + "\n")
    result = _shell(host, f'ANSWERS_FILE="{host.answers}"; printf "[%s]" "$(answer X)"')
    assert result.stdout == f"[{value}]"


def test_the_sample_answers_of_the_guide_generate_a_password(host):
    guide = (REPO / "docs" / "installer.md").read_text()
    sample = re.search(r"```bash\n(MR_INSTALL_HOSTNAME=.*?)```", guide, re.S).group(1)
    own = {"HOSTNAME": HOST, "DATA_DIR": str(host.data)}
    lines = [f"MR_INSTALL_{k}={v}" for k, v in own.items()]
    lines += [x for x in sample.splitlines() if not re.match(r"MR_INSTALL_(HOSTNAME|DATA_DIR|TLS_)", x)]
    host.answers.write_text("\n".join(lines) + "\n")
    result = host.install()
    password = host.state["admin_password"]
    assert re.fullmatch(r"[A-Za-z0-9._-]{16,}", password), "generated, not read from a comment"
    assert password in result.stdout


# --- a fresh install -------------------------------------------------------------------

def test_fresh_install_writes_private_settings_with_new_secrets(host):
    host.install()
    env = host.env_values()
    assert _mode(host.repo / ".env") == 0o600
    assert not any("CHANGE_THIS" in v for v in env.values())
    secrets = {k: env[k] for k in ("SECRET_KEY", "MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD")}
    for key, value in secrets.items():
        assert re.fullmatch(r"[0-9a-f]{64}", value), key
    assert len(set(secrets.values())) == 4
    assert env["DATABASE_URL"] == f"mysql+pymysql://mindrouter:{env['MYSQL_PASSWORD']}@mariadb:3306/mindrouter"
    assert env["ARCHIVE_DATABASE_URL"] == (
        f"mysql+pymysql://mindrouter:{env['MYSQL_PASSWORD']}@mariadb-archive:3307/mindrouter")
    assert env["APP_BASE_URL"] == f"https://{HOST}"
    assert env["CORS_ORIGINS"] == f'["https://{HOST}"]'
    assert env["AZURE_AD_REDIRECT_URI"] == f"https://{HOST}/login/azure/authorized"
    assert env["COMPOSE_FILE"] == "docker-compose.prod.yml"
    assert env["COMPOSE_PROJECT_NAME"] == "mindrouter"
    assert env["INSTALL_LIBREOFFICE"] == "false"
    for var, sub in [("ARTIFACT_HOST_PATH", "artifacts"), ("CHAT_FILES_HOST_PATH", "chat_files"),
                     ("VIDEO_HOST_PATH", "video"), ("MESH_HOST_PATH", "mesh"), ("LOG_HOST_PATH", "logs"),
                     ("MARIADB_HOST_PATH", "mariadb"), ("ARCHIVE_DB_HOST_PATH", "archive-db")]:
        assert env[var] == f"{host.data}/{sub}"
        assert (host.data / sub).is_dir()
    assert "MARIADB_IMAGE_TAG" not in env  # the compose file's pinned default applies
    assert _mode(host.data / "backups") == 0o700
    assert host.state["builds"] == ["false"]


def test_fresh_install_runs_steps_in_a_safe_order(host):
    host.install()
    check = host.index("run --rm --no-deps -T app python -m backend.app.bootstrap check")
    databases = host.index("up -d mariadb mariadb-archive redis")
    migrate = host.index("run --rm --no-deps -T app alembic upgrade head")
    schema = host.index("run --rm --no-deps -T app python -m backend.app.bootstrap schema")
    admin = host.index("run --rm --no-deps -T app python -m backend.app.bootstrap admin")
    up = host.compose_calls().index("up -d")
    assert host.index("build app") < check < host.index("run --rm --no-deps storage-init") < databases
    assert databases < migrate < schema < admin < up


def test_admin_password_goes_in_on_stdin_and_the_key_to_a_private_file(host):
    result = host.install("--json")
    summary = json.loads(result.stdout)
    password, key = host.state["admin_password"], host.state["admin_key"]
    assert summary["admin_password"] == password and len(password) == 20
    assert summary["status"] == "ok" and summary["version"] == VERSION
    key_file = host.repo / ".admin_api_key"
    assert key_file.read_text() == key + "\n"
    assert _mode(key_file) == 0o600
    everything = host.log_file.read_text() + (host.repo / ".install.log").read_text()
    assert password not in everything and key not in everything  # in no argv and no log
    admin_checks = [c for c in host.calls() if "curl" in c and c["curl"][-1].endswith("/api/admin/nodes")]
    assert admin_checks and all(c["config_has_header"] for c in admin_checks)


def test_a_chosen_password_is_used_and_never_shown(host):
    host.write_answers(MR_INSTALL_ADMIN_PASSWORD="correct horse battery")
    result = host.install()
    assert host.state["admin_password"] == "correct horse battery"
    assert "correct horse battery" not in result.stdout + result.stderr
    assert "the one you entered" in result.stdout


def test_state_file_has_no_secrets(host):
    host.install()
    state_text = (host.repo / ".install-state").read_text()
    for key in ("SECRET_KEY", "MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD"):
        assert host.env_values()[key] not in state_text
    state = host.state_values()
    assert state["INSTALLED_VERSION"] == VERSION and state["RESUME"] == "" and state["HOSTNAME"] == HOST
    assert _mode(host.repo / ".install-state") == 0o644


def test_self_signed_certificate_names_the_host(host):
    host.install()
    cert = host.repo / "nginx" / "ssl" / "fullchain.crt"
    text = subprocess.run(["openssl", "x509", "-in", str(cert), "-noout", "-text"], capture_output=True,
                          text=True).stdout
    assert f"DNS:{HOST}" in text
    assert _mode(host.repo / "nginx" / "ssl" / "server.key") == 0o600
    assert host.state_values()["CERTIFICATE"] == "self-signed"


def test_a_provided_certificate_is_checked_and_installed(host):
    cert, key = _make_cert(host, "site")
    host.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(key))
    host.install()
    assert (host.repo / "nginx/ssl/fullchain.crt").read_bytes() == cert.read_bytes()
    assert host.state_values()["CERTIFICATE"] == "provided"


def test_a_key_that_does_not_match_the_certificate_is_refused(host):
    cert, _ = _make_cert(host, "one")
    _, other_key = _make_cert(host, "two")
    host.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(other_key))
    result = host.run()
    assert result.returncode == 2 and "does not belong" in result.stderr
    # Corrected, the same command installs.
    host.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(cert.with_suffix(".key")))
    host.install()


def test_an_upgrade_under_way_does_not_stop_for_a_missing_answers_file(host):
    """An older release hands its --answers on to this one."""
    result = _shell(host, "continue_upgrade() { echo went on; }; main --upgrade-continue --answers /nowhere/answers.env")
    assert result.stdout.strip() == "went on", result.stderr


@pytest.mark.parametrize("kind", ["missing", "directory"])
@pytest.mark.parametrize("args", [(), ("--reconfigure",)])
def test_an_answers_file_that_cannot_be_read_stops_the_run(host, kind, args):
    """Not: carry on with the defaults."""
    host.answers.unlink(missing_ok=True)
    if kind == "directory":
        host.answers.mkdir()
    result = host.run(*args)
    assert result.returncode == 2 and "cannot read the answers file" in result.stderr
    assert not (host.repo / ".env").exists()


@pytest.mark.parametrize("answers,message", [
    ({"MR_INSTALL_HOSTNAME": "mindrouter.example.edu"}, "not a usable public hostname"),
    ({"MR_INSTALL_DATA_DIR": "relative/dir"}, "absolute path"),
    ({"MR_INSTALL_ADMIN_PASSWORD": "short"}, "at least 12 characters"),
    # Neither cut off silently nor taken with the comment in it.
    ({"MR_INSTALL_ADMIN_PASSWORD": "correct horse #1 battery"}, "put the value in quotes"),
    ({"MR_INSTALL_ADMIN_PASSWORD": '"correct"horse #1 battery"'}, "put the value in quotes"),
    ({"MR_INSTALL_DATA_DIR": '"/srv/data #2"'}, "must not contain ' #'"),
    ({"MR_INSTALL_DATA_DIR": "/srv/data:fast"}, "must not contain"),
    ({"MR_INSTALL_LIBREOFFICE": "maybe"}, "MR_INSTALL_LIBREOFFICE: Please type yes or no"),
    ({"MR_INSTALL_TLS_CERT": "/nowhere/site.crt", "MR_INSTALL_TLS_KEY": "/nowhere/site.key"}, "cannot read the certificate"),
])
def test_bad_answers_stop_before_anything_is_written(host, answers, message):
    host.write_answers(**answers)
    result = host.run()
    assert result.returncode == 2 and message in result.stderr
    assert not (host.repo / ".env").exists()
    assert not any(c.startswith(("build", "up", "run")) for c in host.compose_calls())


def test_without_a_terminal_it_asks_for_non_interactive(host):
    result = host.run(interactive=True)
    assert result.returncode == 2 and "--non-interactive" in result.stderr


def test_unknown_option_is_a_usage_error(host):
    assert host.run("--frobnicate").returncode == 2


def test_an_unused_env_is_saved_before_a_fresh_install(host):
    """A copied example that never ran a stack is replaced, but not lost."""
    (host.repo / ".env").write_text("REDIS_PASSWORD=CHANGE_THIS_REDIS_PASSWORD\nAZURE_AD_CLIENT_ID=my-app-id\n")
    result = host.install()
    saved = next((host.repo / ".install-backups").glob("*-install"))
    assert "AZURE_AD_CLIENT_ID=my-app-id" in (saved / "env").read_text()
    assert "saved as" in result.stdout
    assert re.fullmatch(r"[0-9a-f]{64}", host.env_values()["REDIS_PASSWORD"])


def test_an_install_that_stopped_before_its_state_starts_afresh(host):
    """A power cut, or a full disk. With a database, .env holds its passwords."""
    host.state["fail"] = {"build": 1}
    host.save()
    assert host.run().returncode == 1
    (host.repo / ".install-state").unlink()
    old, database = (host.repo / ".env").read_bytes(), host.data / "mariadb/ibdata1"
    database.write_text("a database")
    result = host.run()
    assert result.returncode == 4 and "not taken over" in result.stderr and (host.repo / ".env").read_bytes() == old
    database.unlink()
    host.install()
    assert any(saved.read_bytes() == old for saved in (host.repo / ".install-backups").glob("*-install/env"))
    assert host.state_values()["LAST_RUN"] == "install"


def test_the_key_of_an_earlier_install_is_set_aside(host):
    """It does not belong to the new, empty database; taken for the new one, it
    would leave the install without an admin."""
    (host.repo / ".admin_api_key").write_text("mr2_of_an_earlier_install\n")
    host.install()
    saved = next((host.repo / ".install-backups").glob("*-install"))
    assert (saved / "admin_api_key").read_text() == "mr2_of_an_earlier_install\n"
    assert (host.repo / ".admin_api_key").read_text().strip() == host.state["admin_key"]


def test_a_database_in_the_data_directory_is_refused(host):
    """It was made with other passwords, so the new install could not open it."""
    for name in ("archive-db", "mariadb"):   # each on a new disk of its own
        (host.data / name / "lost+found").mkdir(parents=True)
    host.install()
    shutil.rmtree(host.repo / "nginx/ssl")
    for name in (".env", ".install-state"):
        (host.repo / name).unlink()
    host.state["containers"] = {}
    host.save()
    (host.data / "mariadb/ibdata1").write_text("a database")
    result = host.run()
    assert result.returncode == 2 and f"{host.data}/mariadb is not empty" in result.stderr
    assert not (host.repo / ".env").exists() and not (host.repo / "nginx/ssl").exists()


def test_a_secret_answer_from_the_environment_goes_no_further(host):
    """The stand-in for docker refuses to run with a secret answer around."""
    host.install(env={"MR_INSTALL_ADMIN_PASSWORD": "correct horse battery"})
    assert host.state["admin_password"] == "correct horse battery"


def test_an_ip_address_host_gets_an_ip_certificate(host):
    host.write_answers(MR_INSTALL_HOSTNAME="10.20.30.40")
    host.install(env={"FAKE_HOST": "10.20.30.40"})
    text = subprocess.run(["openssl", "x509", "-in", str(host.repo / "nginx/ssl/fullchain.crt"), "-noout", "-text"],
                          capture_output=True, text=True).stdout
    assert "IP Address:10.20.30.40" in text
    assert host.env_values()["APP_BASE_URL"] == "https://10.20.30.40"


def test_libreoffice_defaults_to_yes(host):
    host.write_answers(MR_INSTALL_LIBREOFFICE=None)
    host.install()
    assert host.env_values()["INSTALL_LIBREOFFICE"] == "true"
    assert host.state["builds"] == ["true"]


# --- preflight -------------------------------------------------------------------------

def test_old_compose_is_refused(host):
    host.state["compose_version"] = "2.20.2"
    host.save()
    result = host.run()
    assert result.returncode == 3 and "too old" in result.stdout
    assert not (host.repo / ".env").exists()


def test_docker_that_cannot_be_reached_is_refused(host):
    host.state["daemon_down"] = True
    host.save()
    result = host.run()
    assert result.returncode == 3 and "cannot run docker" in result.stdout


def test_busy_ports_are_refused(host):
    result = host.run(env={"FAKE_SS": "LISTEN 0 511 0.0.0.0:443 0.0.0.0:*\n"})
    assert result.returncode == 3 and "ports 80 or 443 are in use" in result.stdout


WAZUH_SS = 'LISTEN 0 511 0.0.0.0:443 0.0.0.0:* users:(("node",pid=1341,fd=18))\n'


@pytest.mark.parametrize("ss,ps,named", [
    (WAZUH_SS, "wazuh-dashboard.service", "0.0.0.0:443 (wazuh-dashboard.service)"),
    (WAZUH_SS, "session-3.scope", "0.0.0.0:443 (node, pid 1341)"),
    ('LISTEN 0 4096 0.0.0.0:80 0.0.0.0:* users:(("docker-proxy",pid=77,fd=7))\n', "docker.service",
     "0.0.0.0:80 (a Docker container)"),
    ("LISTEN 0 511 [::]:443 [::]:*\n", "", "[::]:443"),  # ss could not say who
])
def test_a_busy_port_names_who_holds_it(host, ss, ps, named):
    """A Rocky Linux host showed only "0.0.0.0:443": the holder was Wazuh's dashboard."""
    result = _shell(host, f"ps() {{ echo '{ps}'; }}; check_ports; echo failed=$PREFLIGHT_FAILED", env={"FAKE_SS": ss})
    assert f"ports 80 or 443 are in use: {named}\n" in result.stdout
    assert "failed=1" in result.stdout


ROUTE = "1.1.1.1 via 192.0.2.1 dev ens192 src 192.0.2.10 uid 0"


@pytest.mark.parametrize("full,reverse,offered", [
    ("gw.research.your-site.edu", "other.your-site.edu", "gw.research.your-site.edu"),  # a full name wins
    ("gateway", "gw.lab.your-site.edu", "gw.lab.your-site.edu"),  # as on a Rocky Linux host
    ("box.localdomain", "gw.your-site.edu", "gw.your-site.edu"),
    ("gateway", "", "gateway"),  # nothing better: refused later, with a message
])
def test_the_offered_hostname_is_a_usable_dns_name(host, full, reverse, offered):
    getent = f"echo '192.0.2.10  {reverse}'" if reverse else "return 2"
    result = _shell(host, f"hostname() {{ echo {full}; }}; ip() {{ echo '{ROUTE}'; }}; "
                          f"getent() {{ {getent}; }}; default_hostname")
    assert result.stdout == offered


def _firewalld(zones, default="public"):
    """A firewall-cmd that knows the zone of each interface and what each zone allows."""
    cases = "".join(f'  *"--zone={z}"*--list-services*) echo "{svc}" ;;\n' for z, (_, svc) in zones.items())
    iface = "".join(f'  *--get-zone-of-interface={i}*) echo {z} ;;\n' for z, (i, _) in zones.items() if i)
    return ("firewall-cmd() {\n case \"$*\" in\n  --state) return 0 ;;\n" + iface + cases
            + f"  *--get-zone-of-interface*) return 2 ;;\n  --get-default-zone) echo {default} ;;\n"
            + "  *) return 0 ;;\n esac\n}; ")


def test_firewalld_is_checked_in_the_zone_of_the_default_route(host):
    """On a Rocky Linux host ens192 was in a "management" zone that allowed 443; "public" did not."""
    fw = _firewalld({"management": ("ens192", "ssh https"), "public": ("", "ssh")})
    result = _shell(host, f"ip() {{ echo '{ROUTE}'; }}; {fw} check_firewall")
    assert "ok  firewalld allows HTTPS (zone management)" in result.stdout
    fw = _firewalld({"internal": ("ens192", "ssh"), "public": ("", "https")})
    result = _shell(host, f"ip() {{ echo '{ROUTE}'; }}; {fw} check_firewall")
    assert "firewalld zone internal does not list HTTPS" in result.stdout
    fw = _firewalld({"public": ("", "dhcpv6-client ssh")})  # no route known: the default zone
    result = _shell(host, f"ip() {{ return 1; }}; {fw} check_firewall")
    assert "firewalld zone public does not list HTTPS" in result.stdout


def test_the_firewall_line_says_docker_goes_around_it_and_asks_for_no_rules(host):
    """On the Rocky host nginx answered on port 80 from outside although the zone
    listed only 443: Docker's published ports go around firewalld (and ufw)."""
    fw = _firewalld({"public": ("ens192", "ssh")})
    result = _shell(host, f"ip() {{ echo '{ROUTE}'; }}; {fw} check_firewall")
    assert "Docker publishes 80 and 443 around it, so other machines reach them either way" in result.stdout
    assert "!!" not in result.stdout and "firewall-cmd --permanent" not in result.stdout


def test_nginx_published_on_loopback_only_is_warned(host):
    """Only the address nginx really got tells: on the Rocky host Docker's
    "ip": "127.0.0.1" covered only the default bridge, and the stack still
    published on 0.0.0.0, so nothing is guessed from daemon.json."""
    host.state["nginx_port"] = "127.0.0.1:443"
    host.save()
    result = host.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "nginx is published on 127.0.0.1:443 only" in result.stdout
    assert "daemon.json" not in result.stdout
    assert "Press Enter" not in result.stdout  # no one to press it


def test_nginx_published_on_all_addresses_is_not_warned(host):
    result = host.run()
    assert result.returncode == 0 and "is published on" not in result.stdout


def test_composes_progress_lines_are_not_shown_with_the_configuration_check(host):
    """The Rocky install showed "Network ... Creating" and "Container ... Created"
    under "Checking the configuration... ok"."""
    host.state["check_output"] = ("Network mindrouter_mindrouter_network Creating\n"
                                  " Volume mindrouter_redis_data  Created\n"
                                  "Container mindrouter-app-run-3f137f8d6fb1 Created\n"
                                  "warning: SSO is not configured\n")
    host.save()
    result = host.run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "      warning: SSO is not configured" in result.stdout
    for noise in ("mindrouter_mindrouter_network", "mindrouter_redis_data", "mindrouter-app-run-"):
        assert noise not in result.stdout


FILLER = "\n".join(f"INFO: request {i}" for i in range(20))


@pytest.mark.parametrize("line,code,said", [
    ("archive_db_initialized", 0, "ok  the archive database is connected"),
    ("archive_db_init_failed", 5, "XX  the archive database did not connect"),
])
def test_log_checks_hold_when_docker_dies_on_the_closed_pipe(host, line, code, said):
    """On the Rocky host, `compose logs app | grep -q archive_db_initialized` failed
    12 times in 12 under pipefail: grep stopped at line 95 of 168 and Compose died
    writing the rest. The upgrade's check then said the line was missing."""
    host.state.update(slow_pipe=True, logs={"app": f"INFO: started\n{line}\n{FILLER}"})
    host.save()
    result = host.run()
    assert result.returncode == code, result.stdout + result.stderr
    assert said in result.stdout


def test_an_existing_database_volume_is_found_among_many(host):
    """Takeover detection read `docker volume ls -q | grep -qx`: an early match
    among many volumes could make it miss an existing database."""
    host.state.update(slow_pipe=True, volumes=["mindrouter_mariadb_data"] + [f"other_{i}" for i in range(20)])
    host.save()
    result = _shell(host, "detect_existing; echo \"[$EXISTING_WHY]\"")
    assert "database volume mindrouter_mariadb_data" in result.stdout


def test_no_pipeline_ends_in_grep_q():
    """The fix is has_line everywhere; a new `| grep -q` would bring the bug back."""
    code = [line for line in INSTALLER.read_text().splitlines() if not line.lstrip().startswith("#")]
    assert not [line for line in code if re.search(r"\|\s*grep\s+-[a-zA-Z]*q", line)]
    assert not [line for line in code if re.search(r"\|\s*grep\b[^|]*>\s*/dev/null", line)]  # GNU grep stops early here, too


def test_too_little_disk_for_images_is_refused(host):
    result = host.run(env={"FAKE_DF_KB": str(5 * 1024 * 1024)})
    assert result.returncode == 3 and "GB free for Docker images" in result.stdout


# --- failures and carrying on --------------------------------------------------------

def test_a_failed_build_stops_and_the_next_run_carries_on(host):
    host.state["fail"] = {"build": 1}
    host.save()
    first = host.run()
    assert first.returncode == 1 and "Building the app image" in first.stderr
    carry_on = "start ./install.sh again: it carries on from here."
    assert carry_on in first.stderr
    secrets = host.env_values()
    assert host.state_values()["RESUME"] == "install"
    second = host.install()
    assert "Carrying on with the install" in second.stdout
    after = host.env_values()
    for key in ("SECRET_KEY", "MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD"):
        assert after[key] == secrets[key]  # the databases may already have these
    assert host.state_values()["RESUME"] == ""
    # A change that fails is undone, so there is nothing to carry on with.
    host.state["fail"] = {"build": 1}
    host.save()
    host.write_answers(MR_INSTALL_LIBREOFFICE="yes")
    change = host.run("--reconfigure")
    assert change.returncode == 1 and carry_on not in change.stderr


def test_a_failure_after_the_admin_exists_does_not_make_a_second(host):
    host.state["fail"] = {"up_all": 1}
    host.save()
    first = host.run()
    assert first.returncode == 1
    assert "Admin login admin, password" in first.stdout  # shown before the failure
    host.install()
    admins = [c for c in host.compose_calls() if "bootstrap admin" in c]
    assert len(admins) == 1


def test_the_password_is_shown_although_the_key_cannot_be_written(host):
    key_file = host.repo / ".admin_api_key"
    key_file.symlink_to(host.tmp / "nowhere/key")
    first = host.run()
    assert first.returncode == 1 and f"Admin login admin, password {host.state['admin_password']} " in first.stdout
    key_file.unlink()
    second = host.install()
    assert "Administrator:  admin, with the password of the earlier run that created it" in second.stdout


def test_a_failure_with_json_says_that_the_password_was_not_shown(host):
    host.state["fail"] = {"up_all": 1}
    host.save()
    result = host.run("--json")
    assert result.returncode == 1 and result.stdout == ""
    assert "The password made for admin was not shown." in result.stderr
    assert host.state["admin_password"] not in result.stderr


def test_configuration_problems_stop_before_the_databases_start(host):
    host.state["fail"] = {"check": -1}
    host.save()
    result = host.run()
    assert result.returncode == 1 and "SECRET_KEY is the example value" in result.stderr
    assert not any(c.startswith("up ") for c in host.compose_calls())


def test_failed_checks_afterwards_exit_5(host):
    host.state["app_version"] = "0.0.1"
    host.save()
    result = host.run()
    assert result.returncode == 5 and "reports version 0.0.1" in result.stdout


# --- taking over an install made by hand ---------------------------------------------

def _manual_install(host, *, config_file="docker-compose.prod.yml", db_image="mariadb:12.3", env_extra=""):
    paths = {var: str(host.tmp / "old" / sub) for var, sub in [
        ("ARTIFACT_HOST_PATH", "artifacts"), ("CHAT_FILES_HOST_PATH", "chat_files"), ("LOG_HOST_PATH", "logs")]}
    (host.repo / ".env").write_text(
        "COMPOSE_FILE=docker-compose.prod.yml\n"
        f"APP_BASE_URL=https://{HOST}\n"
        "REDIS_PASSWORD=redis-secret-1\n"
        + "".join(f"{k}={v}\n" for k, v in paths.items())
        + f"VIDEO_HOST_PATH={host.tmp}/old/video\nMESH_HOST_PATH={host.tmp}/old/mesh\n"
        + env_extra)
    (host.repo / ".env.prod").write_text(
        "MYSQL_PASSWORD=db-secret-1\nMYSQL_ROOT_PASSWORD=root-secret-1\nSECRET_KEY=session-secret-1\n"
        "DATABASE_URL=mysql+pymysql://mindrouter:db-secret-1@mariadb:3306/mindrouter\n"
        "ARCHIVE_DATABASE_URL=mysql+pymysql://mindrouter:db-secret-1@mariadb-archive:3307/mindrouter\n"
        "LEGACY_ONLY_SETTING=kept\n"
        "ARTIFACT_HOST_PATH=/never/read/by/compose\n")
    ssl = host.repo / "nginx" / "ssl"
    ssl.mkdir(parents=True)
    cert, key = _make_cert(host, "manual")
    shutil.copy(cert, ssl / "fullchain.crt")
    shutil.copy(key, ssl / "server.key")
    files = str(host.repo / config_file)
    app_mounts = [["/data/artifacts", paths["ARTIFACT_HOST_PATH"]],
                  ["/data/chat_files", paths["CHAT_FILES_HOST_PATH"]],
                  ["/var/log/mindrouter", paths["LOG_HOST_PATH"]]]  # video and mesh inside the container
    host.state.update({
        "project": "mindrouter", "working_dir": str(host.repo), "images": ["mindrouter-app"],
        "volumes": ["mindrouter_mariadb_data", "mindrouter_mariadb_archive_data"],
        "containers": {
            "app": {"id": "old-app", "image": "mindrouter-app", "health": "healthy", "mounts": app_mounts,
                    "config_files": files},
            "mariadb": {"id": "old-db", "image": db_image, "health": "healthy",
                        "mounts": [["/var/lib/mysql", "volume:mindrouter_mariadb_data"]], "config_files": files},
            "mariadb-archive": {"id": "old-arch", "image": db_image, "health": "healthy",
                                "mounts": [["/var/lib/mysql", "volume:mindrouter_mariadb_archive_data"]],
                                "config_files": files},
            "nginx": {"id": "old-nginx", "image": "nginx:alpine", "health": "running", "mounts": [],
                      "config_files": files},
        },
    })
    host.save()


def test_adopting_keeps_every_password_setting_and_directory(host):
    _manual_install(host)
    host.install("--yes")
    env = host.env_values()
    assert env["MYSQL_PASSWORD"] == "db-secret-1" and env["SECRET_KEY"] == "session-secret-1"
    assert env["REDIS_PASSWORD"] == "redis-secret-1" and env["MYSQL_ROOT_PASSWORD"] == "root-secret-1"
    assert env["DATABASE_URL"].endswith(":db-secret-1@mariadb:3306/mindrouter")
    assert env["LEGACY_ONLY_SETTING"] == "kept"
    assert env["ARTIFACT_HOST_PATH"] == str(host.tmp / "old" / "artifacts")
    assert "MARIADB_HOST_PATH" not in env and "ARCHIVE_DB_HOST_PATH" not in env  # still the volumes
    assert env["COMPOSE_PROJECT_NAME"] == "mindrouter"
    assert not (host.repo / ".env.prod").exists()
    backups = list((host.repo / ".install-backups").iterdir())
    assert len(backups) == 1 and (backups[0] / "env.prod").exists() and (backups[0] / "env").exists()
    assert host.state_values()["ADOPTED"] == "yes"
    assert not any("bootstrap admin" in c for c in host.compose_calls())  # it has admins already


def test_adopting_backs_up_both_databases_before_migrating(host):
    _manual_install(host)
    env = host.repo / ".env"
    env.write_text(env.read_text().replace(f"PATH={host.tmp}/old/artifacts", f'PATH="{host.tmp}/old/artifacts"'))
    host.install("--yes")
    dumps = [i for i, c in enumerate(host.calls()) if c.get("dumped")]
    assert [host.calls()[i]["dumped"] for i in dumps] == ["mariadb", "mariadb-archive"]
    backup_dir = next((host.tmp / "old").glob("backups/*-adopt"))
    for name in ("mindrouter.sql.gz", "mindrouter-archive.sql.gz"):
        assert (backup_dir / name).stat().st_size > 0
    migrate = host.index("run --rm --no-deps -T app alembic upgrade head")
    dump_call = next(i for i, c in enumerate(host.compose_calls()) if "mariadb-dump" in c)
    assert dump_call < migrate
    assert "MYSQL_ROOT_PASSWORD" in host.compose_calls()[dump_call]  # read inside the container...
    assert "-p" not in host.compose_calls()[dump_call].split()  # ...never on the dump's command line


def test_adopting_copies_videos_and_meshes_out_of_the_container(host):
    _manual_install(host)
    host.install("--yes")
    copies = [a for a in host.docker_calls() if a[:1] == ["cp"]]
    assert copies == [["cp", "old-app:/data/video/.", f"{host.tmp}/old/video/"],
                      ["cp", "old-app:/data/mesh/.", f"{host.tmp}/old/mesh/"]]


def test_adopting_upgrades_mariadb_with_a_clean_shutdown(host):
    _manual_install(host, db_image="mariadb:11.2")
    result = host.install("--yes")
    assert "MariaDB is upgraded too, mariadb:11.2 -> mariadb:12.3" in result.stdout
    stop_app = host.index("stop app nginx")
    stop_db = host.index("stop -t 300 mariadb mariadb-archive")
    assert stop_app < stop_db < host.index("up -d mariadb mariadb-archive redis")
    assert "mariadb upgraded" in result.stdout


def test_adopting_keeps_a_postponed_mariadb_version(host):
    _manual_install(host, db_image="mariadb:11.2", env_extra="MARIADB_IMAGE_TAG=11.2\n")
    result = host.install("--yes")
    assert "MariaDB is upgraded" not in result.stdout
    assert host.env_values()["MARIADB_IMAGE_TAG"] == "11.2"
    assert not any(c.startswith("stop -t 300") for c in host.compose_calls())


def test_adopting_needs_confirmation(host):
    _manual_install(host)
    result = host.run()
    assert result.returncode == 4 and "Nothing was changed" in result.stderr
    assert (host.repo / ".env.prod").exists() and not (host.repo / ".install-state").exists()


def test_the_maintainers_stack_is_left_alone(host):
    """Our own production runs docker-compose.yml; the installer must not touch it."""
    _manual_install(host, config_file="docker-compose.yml")
    before = (host.repo / ".env").read_text()
    result = host.run("--yes")
    assert result.returncode == 4 and "leaves this install alone" in result.stderr
    assert (host.repo / ".env").read_text() == before and (host.repo / ".env.prod").exists()
    assert not any(c.startswith(("build", "up", "stop", "run")) for c in host.compose_calls())


def test_adopting_refuses_to_move_a_database(host):
    _manual_install(host, env_extra=f"MARIADB_HOST_PATH={host.tmp}/somewhere-empty\n")
    result = host.run("--yes")
    assert result.returncode == 4 and "would move data" in result.stderr
    assert (host.repo / ".env.prod").exists()


# --- upgrades ----------------------------------------------------------------------------

def _add_setting(maint):
    """A release that adds a generated secret and a plain setting."""
    example = maint / ".env.prod.example"
    example.write_text(example.read_text() + "\nNEW_TOKEN=CHANGE_THIS_TOKEN\n#NEW_KNOB=3\n")
    script = maint / "install.sh"
    script.write_text(script.read_text().replace(
        "# END SETTINGS TABLE", "NEW_TOKEN                        generated\nNEW_KNOB                         default\n"
        "# END SETTINGS TABLE"))


def test_upgrade_goes_to_the_newest_release_and_keeps_settings(host):
    host.install()
    before = host.env_values()
    new = _next_version(VERSION)
    host.release(new, edit=_add_setting)
    result = host.install()
    assert host.git("rev-parse", "HEAD") == host.git("rev-parse", f"v{new}^{{commit}}")
    env = host.env_values()
    for key, value in before.items():
        assert env[key] == value, key
    assert re.fullmatch(r"[0-9a-f]{64}", env["NEW_TOKEN"]) and "NEW_KNOB" not in env
    assert f"mindrouter-app:{VERSION}-rollback" in host.state["tags"]
    assert host.state_values()["INSTALLED_VERSION"] == new and host.state_values()["RESUME"] == ""
    assert f"To go back to {VERSION}" in result.stdout
    assert "restores the previous image and settings only" in result.stdout
    backup_dir = next(host.data.glob(f"backups/*-upgrade-from-{VERSION}"))
    saved = (backup_dir / "env").read_text()
    assert f"SECRET_KEY={before['SECRET_KEY']}" in saved and "NEW_TOKEN" not in saved
    assert (backup_dir / "commit").read_text().strip() == host.git("rev-parse", f"v{VERSION}^{{commit}}")


def test_going_back_points_to_the_extra_step(host):
    """2.9.137 reads limits, and 2.9.138 kinds of requests, that only
    `alembic downgrade` writes back."""
    guide = (REPO / "deploy/DEPLOYMENT.md").read_text()
    for version, section in (("2.9.137", "2.9.138"), ("2.9.138", "2.9.139"), ("2.9.139", None), ("2.10.0", None)):
        said = _shell(host, f"rollback_note {version} /backup abc123").stdout
        assert f"To go back to {version}:" in said
        assert ("Upgrading an install from" in said) == (section is not None), version
        if section:
            assert said.index(f"Upgrading an install from\nbefore {section}\"") < said.index("git checkout")
            assert f"\n## Upgrading an install from before {section}\n" in guide


def test_upgrade_backs_up_then_migrates_then_restarts(host):
    host.install()
    host.log_file.unlink()
    host.release(_next_version(VERSION))
    host.install()
    calls = host.compose_calls()
    dump = next(i for i, c in enumerate(calls) if "mariadb-dump" in c)
    assert host.index("build app") < host.index("run --rm --no-deps -T app python -m backend.app.bootstrap check")
    assert dump < host.index("run --rm --no-deps -T app alembic upgrade head") < calls.index("up -d")


def test_upgrade_to_a_chosen_ref(host):
    host.install()
    first, second = _next_version(VERSION), _next_version(VERSION, 2)
    host.release(first)
    host.release(second)
    host.install("--ref", f"v{first}")
    assert host.state_values()["INSTALLED_VERSION"] == first


def test_upgrade_refuses_an_older_release(host):
    host.install()
    older = "0.0.1"
    host.release(older)  # a tag whose version is lower than what is installed
    result = host.run("--ref", f"v{older}")
    assert result.returncode == 4 and "does not downgrade" in result.stderr


def test_upgrade_refuses_local_changes(host):
    host.install()
    host.release(_next_version(VERSION))
    (host.repo / "docker-compose.prod.yml").write_text(COMPOSE_TEXT + "\n# local edit\n")
    result = host.run()
    assert result.returncode == 4 and "changed locally" in result.stdout + result.stderr
    assert host.git("rev-parse", "HEAD") == host.git("rev-parse", f"v{VERSION}^{{commit}}")


def test_nothing_newer_just_checks(host):
    host.install()
    host.log_file.unlink()
    result = host.install()
    assert f"No release newer than {VERSION}" in result.stdout
    assert not any(c.startswith(("build", "up", "run")) for c in host.compose_calls())


def test_only_older_tags_is_not_a_downgrade(host):
    """Release tags stop at v2.9.116 today, before install.sh existed: a plain
    run on a newer install must check it, not refuse or move backwards."""
    host.install()
    host.release("0.0.1")
    result = host.install()
    assert "No release newer than" in result.stdout
    assert host.git("rev-parse", "HEAD") == host.git("rev-parse", f"v{VERSION}^{{commit}}")


def test_an_explicit_ref_to_the_current_commit_just_checks(host):
    host.install()
    result = host.install("--ref", f"v{VERSION}")
    assert "Already at" in result.stdout


def test_an_interrupted_upgrade_carries_on_with_its_first_backup(host):
    host.install()
    host.release(_next_version(VERSION))
    host.state["fail"] = {"migrate": 1}
    host.save()
    first = host.run()
    assert first.returncode == 1
    assert host.state_values()["RESUME"] == "upgrade"
    dumps_before = sum(1 for c in host.calls() if c.get("dumped"))
    second = host.install()
    assert "Carrying on with the upgrade" in second.stdout
    assert "keeping the database backups the earlier attempt took" in second.stdout
    assert sum(1 for c in host.calls() if c.get("dumped")) == dumps_before
    assert host.state_values()["RESUME"] == ""


def test_an_upgrade_whose_checkout_fails_leaves_nothing_unfinished(running):
    new = _next_version(VERSION)
    running.release(new, edit=lambda maint: (maint / "notes.txt").write_text("of the release\n"))
    (running.repo / "notes.txt").write_text("the operator's own\n")
    state = (running.repo / ".install-state").read_bytes()
    result = running.run()
    assert result.returncode == 1 and "notes.txt" in result.stderr
    assert (running.repo / ".install-state").read_bytes() == state
    (running.repo / "notes.txt").unlink()
    running.install()
    assert running.state_values()["INSTALLED_VERSION"] == new


def test_ctrl_c_does_not_come_between_the_state_and_the_checkout(running):
    """Git catches it even when its caller ignores it, and would leave half a release."""
    def edit(maint):
        (maint / ".gitattributes").write_text("slow.txt filter=slow\n")
        (maint / "slow.txt").write_text("of the release\n")
    new, busy = _next_version(VERSION), running.tmp / "busy"
    running.git("config", "filter.slow.smudge", f"touch '{busy}'; sleep 1; cat")
    running.release(new, edit=edit)
    dialog = running.dialog("--yes")
    end = time.monotonic() + 20
    while not busy.exists() and time.monotonic() < end:
        time.sleep(0.02)
    dialog.type("\x03")
    assert dialog.end() == 0, dialog.out
    assert running.state_values()["INSTALLED_VERSION"] == new and running.git("status", "--porcelain") == ""


def test_a_moved_checkout_stops_an_unfinished_upgrade(host):
    host.install()
    host.release(_next_version(VERSION))
    host.state["fail"] = {"migrate": 1}
    host.save()
    assert host.run().returncode == 1
    host.git("checkout", "-q", f"v{VERSION}")
    result = host.run()
    assert result.returncode == 4 and "checkout has moved" in result.stderr


# --- reconfigure and status ------------------------------------------------------------

def test_reconfigure_changes_the_hostname_and_libreoffice(host):
    host.install()
    new_host = "ai.mindrouter-test.edu"
    host.write_answers(MR_INSTALL_HOSTNAME=new_host, MR_INSTALL_LIBREOFFICE="yes")
    result = host.run("--reconfigure", env={"FAKE_HOST": new_host})
    assert result.returncode == 0, result.stdout + result.stderr
    env = host.env_values()
    assert env["APP_BASE_URL"] == f"https://{new_host}" and env["CORS_ORIGINS"] == f'["https://{new_host}"]'
    assert env["AZURE_AD_REDIRECT_URI"] == f"https://{new_host}/login/azure/authorized"
    assert env["INSTALL_LIBREOFFICE"] == "true" and host.state["builds"] == ["false", "true"]
    cert = subprocess.run(["openssl", "x509", "-in", str(host.repo / "nginx/ssl/fullchain.crt"), "-noout", "-text"],
                          capture_output=True, text=True).stdout
    assert f"DNS:{new_host}" in cert
    assert host.state_values()["HOSTNAME"] == new_host
    assert _mode(host.repo / ".env") == 0o600


def test_a_certificate_copied_over_the_installers_own_stays(running):
    """Also in its last days. Until now the state calls it self-signed. A name in
    .env that is none for the public does not stop this."""
    _shell(running, 'env_set "$ENV_FILE" APP_BASE_URL https://mindrouter.local')
    cert, key = _make_cert(running, "theirs", issuer="a-real-authority", days=20)
    ssl = running.repo / "nginx/ssl"
    shutil.copy(cert, ssl / "fullchain.crt")
    shutil.copy(key, ssl / "server.key")
    running.write_answers(MR_INSTALL_HOSTNAME="", MR_INSTALL_LIBREOFFICE="yes")
    assert "the certificate expires within 30 days" in running.install("--reconfigure").stdout
    assert (ssl / "fullchain.crt").read_bytes() == cert.read_bytes() and (ssl / "server.key").read_bytes() == key.read_bytes()
    state = running.state_values()
    assert state["CERTIFICATE"] == "provided" and state["HOSTNAME"] == HOST and running.env_values()["INSTALL_LIBREOFFICE"] == "true"


@pytest.mark.parametrize("given,after", [(HOST, HOST), ("", "mindrouter.local")])
def test_a_given_hostname_replaces_one_that_is_not_public(running, given, after):
    """Also when it is the one in the state. A run that only renews a certificate changes no address."""
    _shell(running, 'env_set "$ENV_FILE" APP_BASE_URL https://mindrouter.local AZURE_AD_REDIRECT_URI https://mindrouter.local/login')
    running.write_answers(MR_INSTALL_HOSTNAME=given)
    running.install("--reconfigure")
    env = running.env_values()
    assert env["APP_BASE_URL"] == f"https://{after}" and env["AZURE_AD_REDIRECT_URI"] == f"https://{after}/login"


def test_a_checkout_that_is_ahead_is_not_built_by_reconfigure(running):
    """Somebody pulled it, and the database is not ready for it. A certificate can be renewed all the same."""
    running.state["app_version"] = "2.9.1"
    running.save()
    running.write_answers(MR_INSTALL_LIBREOFFICE="yes")
    result = running.run("--reconfigure")
    assert result.returncode == 4 and f"MindRouter runs 2.9.1, but this checkout is {VERSION}. Finish the update" in result.stderr
    assert not any(c.startswith(("build", "up")) for c in running.compose_calls())
    cert, key = _make_cert(running, "renewed")
    running.write_answers(MR_INSTALL_TLS_CERT=str(cert), MR_INSTALL_TLS_KEY=str(key))
    assert running.run("--reconfigure").returncode == 5   # the checks at the end name the version
    assert running.state_values()["INSTALLED_VERSION"] == "2.9.1"
    assert (running.repo / "nginx/ssl/fullchain.crt").read_bytes() == cert.read_bytes()


def test_only_one_run_at_a_time(running):
    other = subprocess.Popen([sys.executable, "-c", "input()", "install.sh"], stdin=subprocess.PIPE)
    (running.repo / ".install-pid").write_text(f"{other.pid}\n")
    for args in ((), ("--sso",)):
        result = running.run(*args)
        assert result.returncode == 4 and f"stop it with: kill {other.pid}" in result.stderr
    assert running.run("--status").returncode == 0
    other.communicate(b"\n")
    running.install()


def test_status_reports_versions_and_services(host):
    host.install()
    result = host.run("--status", "--json")
    status = json.loads(result.stdout)
    assert status["installed_version"] == VERSION and status["running_version"] == VERSION
    assert status["services"]["app"] == "healthy" and status["url"] == f"https://{HOST}"


def test_status_before_any_install(host):
    result = host.run("--status")
    assert result.returncode == 2 and "not installed with this installer" in result.stderr


# --- the banner ------------------------------------------------------------------------

def test_banner_falls_back_to_plain_text_without_a_terminal(host):
    result = host.install()
    assert "\x1b[" not in result.stdout
    assert f"MindRouter installer {VERSION}" in result.stdout


def test_static_banner_spells_the_name():
    out = subprocess.run(["bash", str(REPO / "deploy/install/banner.sh"), "--static"],
                         capture_output=True, text=True, env={"LANG": "C", "PATH": os.environ["PATH"]}).stdout
    assert "\x1b[" not in out and "fair-share routing" in out
