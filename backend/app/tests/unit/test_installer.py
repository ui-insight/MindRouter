"""install.sh: the settings it writes, the order it runs things in, and what
it refuses to do.

The installer runs for real (bash, git, openssl) against a fake ``docker``
that records every call and answers like Docker and Compose would, plus
stand-ins for curl, sudo, ss, df and getent. Nothing here builds an image or
starts a container; an install on a real host is in TESTING.md.
"""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
INSTALLER = REPO / "install.sh"
EXAMPLE_TEXT = (REPO / ".env.prod.example").read_text()
COMPOSE_TEXT = (REPO / "docker-compose.prod.yml").read_text()
VERSION = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]
HOST = "gateway.mindrouter-test.edu"

pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("openssl") is None,
                                reason="needs git and openssl")


def _next_version(version, step=1):
    major, minor, patch = (int(x) for x in version.split("."))
    return f"{major}.{minor}.{patch + step}"


# --- the stand-ins ---------------------------------------------------------------

FAKE_DOCKER = r'''
import json, os, re, sys

state_path = os.environ["FAKE_STATE"]
with open(state_path) as f:
    st = json.load(f)
argv = sys.argv[1:]
entry = {"argv": argv}
APP_MOUNTS = [("/data/artifacts", "ARTIFACT_HOST_PATH", "/opt/mindrouter/artifacts"),
              ("/data/chat_files", "CHAT_FILES_HOST_PATH", "/opt/mindrouter/chat_files"),
              ("/data/video", "VIDEO_HOST_PATH", "/opt/mindrouter/video"),
              ("/data/mesh", "MESH_HOST_PATH", "/opt/mindrouter/mesh"),
              ("/var/log/mindrouter", "LOG_HOST_PATH", "/opt/mindrouter/logs")]


def finish(code=0):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(entry) + "\n")
    with open(state_path, "w") as f:
        json.dump(st, f)
    sys.exit(code)


def failing(name):
    n = st.setdefault("fail", {}).get(name, 0)
    if n:
        if n > 0:
            st["fail"][name] = n - 1
        return True
    return False


def read_env(directory):
    env = {}
    path = os.path.join(directory, ".env")
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line.rstrip("\n"))
            if m:
                env[m.group(1)] = m.group(2)
    return env


def project_version(directory):
    text = open(os.path.join(directory, "pyproject.toml")).read()
    return re.search(r'^version = "(.*)"$', text, re.M).group(1)


def db_image(env):
    return "mariadb:" + env.get("MARIADB_IMAGE_TAG", "12.3")


def mounts_for(service, env, project):
    if service == "app":
        return [[t, env.get(var, default)] for t, var, default in APP_MOUNTS]
    if service == "mariadb":
        return [["/var/lib/mysql", env.get("MARIADB_HOST_PATH") or "volume:%s_mariadb_data" % project]]
    if service == "mariadb-archive":
        return [["/var/lib/mysql", env.get("ARCHIVE_DB_HOST_PATH") or "volume:%s_mariadb_archive_data" % project]]
    return []


def emit(text):
    """Writes lines like docker does. With slow_pipe, one at a time with a
    pause, and dying on a closed pipe: so a reader that stops at its first
    match (grep -q) makes the writer fail, as docker compose logs did."""
    import time
    for line in text.split("\n"):
        try:
            print(line, flush=True)
        except BrokenPipeError:
            with open(os.environ["FAKE_LOG"], "a") as f:
                f.write(json.dumps(entry) + "\n")
            os._exit(141)
        if st.get("slow_pipe"):
            time.sleep(0.05)


def by_id(cid):
    for svc, c in st["containers"].items():
        if c["id"] == cid:
            return svc, c
    return None, None


if argv[:1] == ["info"]:
    if st.get("daemon_down"):
        finish(1)
    if "--format" in argv:
        fmt = argv[argv.index("--format") + 1]
        print(st["root_dir"] if "DockerRootDir" in fmt else "[name=seccomp]")
    finish(0)

if argv[:1] == ["version"]:
    print("29.1.0")
    finish(0)

if argv[:2] == ["compose", "version"]:
    print(st.get("compose_version", "2.29.7"))
    finish(0)

if argv[:1] == ["compose"]:
    rest = argv[1:]
    directory = None
    while rest and rest[0] in ("-f", "--project-directory"):
        if rest[0] == "--project-directory":
            directory = rest[1]
        rest = rest[2:]
    env = read_env(directory)
    project = env.get("COMPOSE_PROJECT_NAME") or os.path.basename(directory)
    sub, args = rest[0], rest[1:]
    flags = [a for a in args if a.startswith("-")]
    words = [a for a in args if not a.startswith("-")]
    st.setdefault("containers", {})

    if sub == "ps":
        if not os.path.exists(os.path.join(directory, ".env")):
            finish(1)  # Compose cannot read the stack without .env
        c = st["containers"].get(words[0]) if words else None
        if c:
            print(c["id"])
        finish(0)
    if sub == "config":
        svc = words[0]
        print(db_image(env) if svc.startswith("mariadb") else {"redis": "redis:7-alpine"}.get(svc, svc))
        finish(0)
    if sub == "build":
        if failing("build"):
            print("ERROR: failed to solve", file=sys.stderr)
            finish(1)
        st.setdefault("builds", []).append(env.get("INSTALL_LIBREOFFICE"))
        st.setdefault("images", []).append(project + "-app")
        finish(0)
    if sub == "pull":
        finish(1 if failing("pull") else 0)
    if sub == "run":
        i = 0
        while args[i].startswith("-"):
            i += 1
        svc, cmd = args[i], " ".join(args[i + 1:])
        if svc == "storage-init":
            finish(0)
        if cmd == "python -m backend.app.bootstrap check":
            sys.stderr.write(st.get("check_output", ""))
            if failing("check"):
                print("error: SECRET_KEY is the example value", file=sys.stderr)
                finish(1)
            finish(0)
        if cmd == "alembic upgrade head":
            finish(1 if failing("migrate") else 0)
        if cmd == "python -m backend.app.bootstrap schema":
            finish(0)
        if cmd.startswith("python -m backend.app.bootstrap admin"):
            password = sys.stdin.read()
            entry["stdin_bytes"] = len(password)
            if st.get("admin_exists"):
                print("an admin already exists", file=sys.stderr)
                finish(3)
            st["admin_password"] = password.rstrip("\n")
            st["admin_exists"] = True
            st["admin_key"] = "mr2_" + "k" * 43
            print(st["admin_key"])
            finish(0)
        print("unexpected run: " + cmd, file=sys.stderr)
        finish(99)
    if sub == "up":
        services = words or ["nginx", "app", "mariadb", "mariadb-archive", "redis"]
        if not words and failing("up_all"):
            finish(1)
        for svc in services:
            image = db_image(env) if svc.startswith("mariadb") else (project + "-app" if svc == "app" else svc)
            old = st["containers"].get(svc)
            if old and old["image"] != image and svc.startswith("mariadb"):
                st.setdefault("db_upgraded", []).append(svc)
            st["containers"][svc] = {"id": "cid-" + svc, "image": image, "health": "healthy",
                                     "mounts": mounts_for(svc, env, project),
                                     "config_files": os.path.join(directory, "docker-compose.prod.yml")}
        st["working_dir"] = directory
        st["project"] = project
        finish(0)
    if sub in ("stop", "restart"):
        finish(0)
    if sub == "port":
        print(st.get("nginx_port", "0.0.0.0:443"))
        finish(0)
    if sub == "exec":
        i = 0
        while args[i].startswith("-"):
            i += 1
        svc, cmd = args[i], " ".join(args[i + 1:])
        if svc == "app" and "app_version" in cmd:
            print(st.get("app_version") or project_version(directory))
        elif svc == "app" and "readyz" in cmd:
            print(st.get("readyz", '{"status":"not_ready","checks":{"database":true,"schema":true,"backends":false},"timestamp":"x"}'))
        elif "mariadb-dump" in cmd:
            if failing("dump"):
                finish(2)
            entry["dumped"] = svc
            print("-- MariaDB dump 10.19\nCREATE TABLE users (id int);\n-- Dump completed on 2026-12-20 12:00:00")
        elif "SELECT" in cmd:
            print("0")
        finish(0)
    if sub == "logs":
        svc = words[-1]
        default = {"app": "archive_db_initialized"}.get(svc, "")
        if svc.startswith("mariadb") and svc in st.get("db_upgraded", []):
            default = "Finished mariadb-upgrade"
        emit(st.get("logs", {}).get(svc, default))
        finish(0)
    finish(0)

if argv[:1] == ["ps"]:
    filters = [argv[i + 1] for i, a in enumerate(argv) if a == "--filter"]
    fmt = argv[argv.index("--format") + 1] if "--format" in argv else ""
    for flt in filters:
        key, _, value = flt[len("label="):].partition("=")
        if key == "com.docker.compose.project.working_dir" and st.get("containers") and st.get("working_dir") == value:
            print(st.get("project", ""))
        if key == "com.docker.compose.project" and value == st.get("project"):
            for c in st.get("containers", {}).values():
                print(c["config_files"] if "config_files" in fmt else c["id"])
    finish(0)

if argv[:2] == ["volume", "ls"]:
    emit("\n".join(st.get("volumes", [])))
    finish(0)

if argv[:1] == ["inspect"]:
    fmt, cid = argv[argv.index("--format") + 1], argv[-1]
    svc, c = by_id(cid)
    if not c:
        finish(1)
    if "Health" in fmt:
        print(c["health"])
    elif "Config.Image" in fmt:
        print(c["image"])
    elif "Mounts" in fmt:
        for dest, src in c["mounts"]:
            print(dest + "|" + src)
    finish(0)

if argv[:2] == ["image", "inspect"]:
    finish(0 if argv[2] in st.get("images", []) else 1)
if argv[:2] == ["image", "tag"]:
    st.setdefault("tags", []).append(argv[3])
    finish(0)
if argv[:1] in (["cp"], ["start"]):
    finish(0)
print("fake docker: unexpected " + " ".join(argv), file=sys.stderr)
finish(98)
'''

FAKE_CURL = r'''
import json, os, re, sys

with open(os.environ["FAKE_STATE"]) as f:
    st = json.load(f)
args = sys.argv[1:]
url = [a for a in args if a.startswith("http")][-1]
config = sys.stdin.read() if "--config" in args else ""
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps({"curl": args, "config_has_header": "Authorization" in config}) + "\n")
if not url.startswith("https://" + os.environ["FAKE_HOST"]):
    sys.exit(0)  # the build's download sites
code = "200"
if url.endswith("/api/admin/nodes"):
    m = re.search(r'Authorization: Bearer (\S+)"', config)
    code = "200" if m and m.group(1) == st.get("admin_key") else "401"
if st.get("https_down"):
    if "-w" in args:
        sys.stdout.write("000")
    sys.exit(7)
if "-w" in args:
    sys.stdout.write(code)
'''

FAKE_SUDO = """#!/bin/bash
[ "$1" = "-n" ] && shift
case "$1" in chown) echo "$*" >>"$FAKE_SUDO_LOG"; exit 0 ;; esac
exec "$@"
"""


def _write_exe(path, text):
    path.write_text(text)
    path.chmod(0o755)


class Host:
    """A checkout on a pretend gateway host, with the stand-ins on PATH."""

    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.bin = tmp_path / "bin"
        self.bin.mkdir()
        self.data = tmp_path / "data"
        self.state_file = tmp_path / "fake-state.json"
        self.log_file = tmp_path / "fake-calls.jsonl"
        self.sudo_log = tmp_path / "sudo.log"
        self.answers = tmp_path / "answers.env"
        self.origin = tmp_path / "origin.git"
        self.maint = tmp_path / "maintainer"
        self.repo = tmp_path / "host" / "mindrouter"
        python = sys.executable
        _write_exe(self.bin / "docker", f"#!{python} -I\n" + FAKE_DOCKER)
        _write_exe(self.bin / "curl", f"#!{python} -I\n" + FAKE_CURL)
        _write_exe(self.bin / "sudo", FAKE_SUDO)
        _write_exe(self.bin / "ss", '#!/bin/bash\nprintf "%s" "${FAKE_SS:-}"\n')
        _write_exe(self.bin / "getent", "#!/bin/bash\nexit 0\n")
        _write_exe(self.bin / "df", '#!/bin/bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
                                    'echo "fake 2000000000 0 ${FAKE_DF_KB:-900000000} 0% /"\n')
        self.state = {"root_dir": str(tmp_path)}
        self.save()
        self.env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "LANG": "C",
            "TERM": "dumb",
            "FAKE_STATE": str(self.state_file),
            "FAKE_LOG": str(self.log_file),
            "FAKE_SUDO_LOG": str(self.sudo_log),
            "FAKE_HOST": HOST,
            "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@test.invalid",
            "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@test.invalid",
            "GIT_CONFIG_NOSYSTEM": "1",
            "MR_INSTALL_WAIT_SECONDS": "5",
        }
        self._make_release()
        self.write_answers()

    # -- fake state ------------------------------------------------------------

    def save(self):
        self.state_file.write_text(json.dumps(self.state))

    def load(self):
        self.state = json.loads(self.state_file.read_text())
        return self.state

    def calls(self):
        if not self.log_file.exists():
            return []
        return [json.loads(line) for line in self.log_file.read_text().splitlines()]

    def docker_calls(self):
        return [c["argv"] for c in self.calls() if "argv" in c]

    def compose_calls(self):
        """Compose subcommands with their arguments, without -f/--project-directory."""
        out = []
        for argv in self.docker_calls():
            if argv[:1] == ["compose"] and argv[1] != "version":
                out.append(" ".join(argv[5:]))
        return out

    def index(self, prefix):
        for i, call in enumerate(self.compose_calls()):
            if call.startswith(prefix):
                return i
        raise AssertionError(f"no compose call starting {prefix!r} in {self.compose_calls()}")

    # -- the checkout ----------------------------------------------------------

    def git(self, *args, cwd=None):
        return subprocess.run(["git", *args], cwd=cwd or self.repo, env=self.env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def _make_release(self):
        """A maintainer repository with this release tagged, pushed to a bare
        origin, and the host's clone of that tag."""
        self.maint.mkdir()
        for rel in ("install.sh", "deploy/install/banner.sh", "docker-compose.prod.yml",
                    ".env.prod.example", ".gitignore", "nginx/nginx.conf"):
            dest = self.maint / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / rel, dest)
        self.set_version(VERSION)
        self.git("init", "-q", cwd=self.maint)
        self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=self.maint)  # git 2.27 has no init -b
        self.git("add", "-A", cwd=self.maint)
        self.git("commit", "-q", "-m", "release", cwd=self.maint)
        self.git("tag", f"v{VERSION}", cwd=self.maint)
        subprocess.run(["git", "init", "-q", "--bare", str(self.origin)], env=self.env, check=True)
        self.git("push", "-q", "--tags", str(self.origin), "main", cwd=self.maint)
        self.repo.parent.mkdir()
        self.git("clone", "-q", str(self.origin), str(self.repo), cwd=self.tmp)
        self.git("checkout", "-q", f"v{VERSION}")

    def set_version(self, version):
        (self.maint / "pyproject.toml").write_text(f'[project]\nname = "mindrouter"\nversion = "{version}"\n')

    def release(self, version, edit=None):
        """Publishes a new tagged release to origin; edit(maintainer_dir) may change files."""
        self.set_version(version)
        if edit:
            edit(self.maint)
        self.git("add", "-A", cwd=self.maint)
        self.git("commit", "-q", "-m", f"release {version}", cwd=self.maint)
        self.git("tag", f"v{version}", cwd=self.maint)
        self.git("push", "-q", "--tags", str(self.origin), "main", cwd=self.maint)

    def write_answers(self, **overrides):
        answers = {"MR_INSTALL_HOSTNAME": HOST, "MR_INSTALL_DATA_DIR": str(self.data),
                   "MR_INSTALL_LIBREOFFICE": "no"}
        answers.update(overrides)
        self.answers.write_text("".join(f"{k}={v}\n" for k, v in answers.items() if v is not None))

    # -- running it ------------------------------------------------------------

    def run(self, *args, env=None, stdin=subprocess.DEVNULL, interactive=False):
        argv = ["bash", str(self.repo / "install.sh")]
        if not interactive:
            argv += ["--non-interactive", "--answers", str(self.answers)]
        result = subprocess.run(argv + list(args), cwd=self.repo, env={**self.env, **(env or {})},
                                stdin=stdin, capture_output=True, text=True, timeout=180)
        self.load()
        return result

    def install(self, *args, **kw):
        result = self.run(*args, **kw)
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    def env_values(self):
        values = {}
        for line in (self.repo / ".env").read_text().splitlines():
            m = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line)
            if m:
                assert m.group(1) not in values, f"{m.group(1)} is set twice in .env"
                values[m.group(1)] = m.group(2)
        return values

    def state_values(self):
        return dict(line.split("=", 1) for line in (self.repo / ".install-state").read_text().splitlines()
                    if "=" in line and not line.startswith("#"))


@pytest.fixture
def host(tmp_path):
    return Host(tmp_path)


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _shell(host, script, env=None):
    """Runs bash with install.sh's functions loaded (main is not run)."""
    return subprocess.run(["bash", "-c", f'MR_INSTALL_SOURCED=1; . "{host.repo}/install.sh"; set +e; {script}'],
                          cwd=host.repo, env={**host.env, **(env or {})}, capture_output=True, text=True,
                          timeout=60)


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


# --- helpers ---------------------------------------------------------------------------

def test_env_set_replaces_uncomments_or_appends(host):
    f = host.tmp / "e.env"
    f.write_text("A=1\n#B=example\nA=2\n")
    f.chmod(0o644)
    result = _shell(host, f'env_set "{f}" A 3; env_set "{f}" B 4; env_set "{f}" C "x y"; env_get "{f}" A')
    assert result.stdout == "3"
    assert f.read_text() == "A=1\nB=4\nA=3\nC=x y\n"
    assert _mode(f) == 0o600


def test_version_comparison(host):
    script = "; ".join(f"ver_ge {a} {b} && echo y || echo n" for a, b in
                       [("2.9.128", "2.9.128"), ("2.9.129", "2.9.128"), ("2.10.0", "2.9.200"),
                        ("2.9.99", "2.9.100"), ("2.24", "2.24.0"), ("5.0.2", "2.24")])
    assert _shell(host, script).stdout.split() == ["y", "y", "y", "n", "y", "y"]


@pytest.mark.parametrize("name,good", [
    ("mindrouter.uidaho.edu", True), ("gw.research.example-univ.org", True), ("10.1.2.3", True),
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


def _make_cert(host, name, cn=HOST):
    key, cert = host.tmp / f"{name}.key", host.tmp / f"{name}.crt"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "90", "-subj", f"/CN={cn}",
                    "-addext", f"subjectAltName=DNS:{cn}", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    return cert, key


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


ROUTE = "1.1.1.1 via 172.27.192.1 dev ens192 src 172.27.192.238 uid 0"


@pytest.mark.parametrize("full,reverse,offered", [
    ("gw.research.uidaho.edu", "other.uidaho.edu", "gw.research.uidaho.edu"),  # a full name wins
    ("mrinstalltest", "mrinstallrocky.nkn.uidaho.edu", "mrinstallrocky.nkn.uidaho.edu"),  # as on the Rocky host
    ("box.localdomain", "gw.uidaho.edu", "gw.uidaho.edu"),
    ("mrinstalltest", "", "mrinstalltest"),  # nothing better: refused later, with a message
])
def test_the_offered_hostname_is_a_usable_dns_name(host, full, reverse, offered):
    getent = f"echo '172.27.192.238  {reverse}'" if reverse else "return 2"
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
    """The Rocky host's ens192 was in a "management" zone that allowed 443; "public" did not."""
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


def test_too_little_disk_for_images_is_refused(host):
    result = host.run(env={"FAKE_DF_KB": str(5 * 1024 * 1024)})
    assert result.returncode == 3 and "GB free for Docker images" in result.stdout


# --- failures and carrying on --------------------------------------------------------

def test_a_failed_build_stops_and_the_next_run_carries_on(host):
    host.state["fail"] = {"build": 1}
    host.save()
    first = host.run()
    assert first.returncode == 1 and "Building the app image" in first.stderr
    secrets = host.env_values()
    assert host.state_values()["RESUME"] == "install"
    second = host.install()
    assert "Carrying on with the install" in second.stdout
    after = host.env_values()
    for key in ("SECRET_KEY", "MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD"):
        assert after[key] == secrets[key]  # the databases may already have these
    assert host.state_values()["RESUME"] == ""


def test_a_failure_after_the_admin_exists_does_not_make_a_second(host):
    host.state["fail"] = {"up_all": 1}
    host.save()
    first = host.run()
    assert first.returncode == 1
    assert "Admin login admin, password" in first.stdout  # shown before the failure
    host.install()
    admins = [c for c in host.compose_calls() if "bootstrap admin" in c]
    assert len(admins) == 1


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
