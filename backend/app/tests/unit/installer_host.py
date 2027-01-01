"""A pretend gateway host for the tests of install.sh.

``Host`` is a checkout with stand-ins on PATH: a ``docker`` that records every
call and answers like Docker and Compose would, and small ones for curl, sudo,
ss, df, getent, hostname and ip. ``Dialog`` runs the installer on a real
pseudo-terminal, where it asks its questions.
"""

import fcntl
import json
import os
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import termios
import time
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]
VERSION = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]
HOST = "gateway.mindrouter-test.edu"
TENANT, CLIENT = "1111111e-2222-3333-4444-555555555555", "aaaaaaaa-2222-3333-4444-555555555555"
FACULTY, STAFF = "9f1c2d3e-0000-1111-2222-333344445555", "9f1c2d3e-0000-1111-2222-333344446666"
SECRET = "q~8Q$HOME #not-a-comment_x"   # all that .env could get wrong


def _knows_names(program):
    """Can this openssl say whether a certificate names a host? LibreSSL cannot."""
    said = subprocess.run([program, "x509", "-help"], capture_output=True, text=True)
    return "-checkhost" in said.stdout + said.stderr


# The pretend host gets an OpenSSL as on Linux when there is one.
OPENSSL = shutil.which("openssl")
KNOWS_NAMES = False
for _program in (OPENSSL, "/opt/homebrew/opt/openssl@3/bin/openssl", "/usr/local/opt/openssl@3/bin/openssl"):
    if _program and os.path.exists(_program) and _knows_names(_program):
        OPENSSL, KNOWS_NAMES = _program, True
        break


def next_version(version, step=1):
    major, minor, patch = (int(x) for x in version.split("."))
    return f"{major}.{minor}.{patch + step}"


# --- the stand-ins ---------------------------------------------------------------

# The state (Host.state) tells docker how to behave:
#   fail  {"up -d --no-deps app": 1}         this call fails once (-1: always)
#   slow  {"up -d --no-deps app": [20, 0]}   takes 20 seconds, the next time none
#   health  {"app": ["unhealthy"]}           what comes of the next start (then: healthy)
#   groups  {"decided_by": "both", ...}      who decides about groups, as in the database
# A key is the start of a Compose call, or one of the names used below.
FAKE_DOCKER = r'''
import json, os, re, signal, sys, time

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


def note(what):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(what) + "\n")


def save():
    with open(state_path, "w") as f:
        json.dump(st, f)


def finish(code=0):
    note(entry)
    save()
    sys.exit(code)


def failing(name):
    n = st.setdefault("fail", {}).get(name, 0)
    if n:
        if n > 0:
            st["fail"][name] = n - 1
        return True
    return False


def interrupted(*_):
    """Like docker compose: it catches the signal, even one the caller ignores,
    and ends with a status of its own."""
    entry["interrupted"] = True
    finish(130)


def as_told(call):
    """Is slow or fails where the test wants it."""
    def meant(table):
        return [k for k in st.get(table, {}) if call == k or call.startswith(k + " ")]
    for key in meant("slow"):
        if st["slow"][key]:
            seconds = st["slow"][key].pop(0)
            save()
            signal.signal(signal.SIGINT, interrupted)
            note({"slow": call})
            time.sleep(seconds)
            signal.signal(signal.SIGINT, signal.SIG_DFL)
    for key in meant("fail"):
        if failing(key):
            print("the stand-in was told to fail at: " + call, file=sys.stderr)
            finish(1)


def unquoted(value):
    """A value of .env as Compose reads it. An unquoted $ would be replaced and
    an unquoted ' #' would start a comment, so neither may be there."""
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    if "$" in value or re.search(r"\s#", value):
        print("the stand-in cannot read this value in .env", file=sys.stderr)
        finish(96)
    return value


def read_env(directory):
    env = {}
    path = os.path.join(directory, ".env")
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line.rstrip("\n"))
            if m:
                env[m.group(1)] = unquoted(m.group(2))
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
    for line in text.split("\n"):
        try:
            print(line, flush=True)
        except BrokenPipeError:
            note(entry)
            os._exit(141)
        if st.get("slow_pipe"):
            time.sleep(0.05)


GROUPS = ["students Students", "staff Staff", "faculty Faculty", "researchers Researchers", "nerds Nerds", "other Other"]


def bootstrap_groups(options, env):
    """python -m backend.app.bootstrap groups, as in backend/app/bootstrap/groups.py."""
    now = st.setdefault("groups", {})
    for key, value in (("decided_by", "mindrouter"), ("trial", False), ("rules", []), ("people", 0), ("list", GROUPS)):
        now.setdefault(key, value)
    if not options:
        print("decided_by=%s\ntrial=%s\nrules=%d\nentra_people=%d" % (
            now["decided_by"], "yes" if now["trial"] else "no", len(now["rules"]), now["people"]))
        for line in now["list"]:
            print("group=" + line)
        return 0
    rules = [options[i + 1] for i, word in enumerate(options) if word == "--rule"]
    chosen = options[options.index("--decided-by") + 1] if "--decided-by" in options else None
    if now["rules"] and rules and rules != now["rules"]:
        print("Not saved: there are %d rules already, so nothing was changed. Change rules here: %s/admin/group-rules" % (
            len(now["rules"]), env["APP_BASE_URL"]), file=sys.stderr)
        return 3
    now.update(decided_by=chosen or now["decided_by"], trial=False, rules=rules or now["rules"])
    print("saved")
    return 0


def by_id(cid):
    for svc, c in st["containers"].items():
        if c["id"] == cid:
            return svc, c
    return None, None


if any(re.match("MR_INSTALL_.*(PASSWORD|SECRET)$", name) for name in os.environ):
    print("a secret answer was handed on to docker", file=sys.stderr)
    finish(95)

if st.get("needs_sudo") and not os.environ.get("VIA_SUDO"):
    print("permission denied while trying to connect to the docker API", file=sys.stderr)
    finish(1)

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
    image_ids = st.setdefault("image_ids", {})
    as_told(" ".join(rest))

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
        given = dict(a.split("=", 1) for a in words if "=" in a)
        st.setdefault("builds", []).append(given.get("INSTALL_LIBREOFFICE", env.get("INSTALL_LIBREOFFICE")))
        st.setdefault("images", []).append(project + "-app")
        image_ids[project + "-app"] = "build %d" % len(st["builds"])
        finish(0)
    if sub == "pull":
        finish(0)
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
        if cmd.startswith("python -m backend.app.bootstrap groups"):
            finish(bootstrap_groups(args[i + 5:], env))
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
            coming = st.get("health", {}).get(svc) or ["healthy"]
            st["containers"][svc] = {"id": "cid-" + svc, "image": image, "health": coming.pop(0),
                                     "mounts": mounts_for(svc, env, project),
                                     "image_id": image_ids.get(image), "env": env if svc == "app" else {},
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
        elif svc == "app" and cmd == "python -m backend.app.bootstrap groups":
            finish(bootstrap_groups([], env))
        elif "mariadb-dump" in cmd:
            if failing("dump"):
                finish(2)
            entry["dumped"] = svc
            print("-- MariaDB dump 10.19\nCREATE TABLE users (id int);\n-- Dump completed on 2026-12-20 12:00:00")
        elif "SELECT" in cmd:
            print("0")
        else:
            print("unexpected exec: " + cmd, file=sys.stderr)
            finish(97)
        finish(0)
    if sub == "logs":
        svc = words[-1]
        default = {"app": "archive_db_initialized"}.get(svc, "")
        if svc.startswith("mariadb") and svc in st.get("db_upgraded", []):
            default = "Finished mariadb-upgrade"
        emit(st.get("logs", {}).get(svc, default))
        finish(0)
    print("unexpected compose call: " + " ".join(rest), file=sys.stderr)
    finish(98)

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
    ids = st.setdefault("image_ids", {})
    st.setdefault("tags", []).append(argv[3])
    st.setdefault("images", []).append(argv[3])
    ids[argv[3]] = ids.get(argv[2])
    finish(0)
if argv[:2] == ["image", "rm"]:
    st["images"] = [i for i in st.get("images", []) if i != argv[2]]
    st.get("image_ids", {}).pop(argv[2], None)
    finish(0)
if argv[:1] in (["cp"], ["start"]):
    finish(0)
print("fake docker: unexpected " + " ".join(argv), file=sys.stderr)
finish(98)
'''

# The state tells curl what the sign-in providers answer:
#   microsoft  ["7000215", "ok"]   to a try of the three values, one after the other (the
#                                  last one stays); "silent": no answer
#   pages      {url: text}         a provider's public page; a number: this HTTP status
#   knows_address  {"entra": True} whether the provider knows our redirect address
#                                  (without it: a page that says nothing about that)
FAKE_CURL = r'''
import base64, hashlib, json, os, re, sys, time
from urllib.parse import parse_qs, quote, urlencode, urlsplit

with open(os.environ["FAKE_STATE"]) as f:
    st = json.load(f)
args = sys.argv[1:]
url = [a for a in args if a.startswith("http")][-1]
what = args[args.index("-w") + 1] if "-w" in args else ""
call = {"curl": args}
app = st.get("containers", {}).get("app", {}).get("env", {})


def note():
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps(call) + "\n")


def answer(text="", status=200, to="", code=0):
    note()
    if "-o" not in args:
        sys.stdout.write(text)
    sys.stdout.write(what.replace("\\n", "\n").replace("%{http_code}", "%03d" % status).replace("%{redirect_url}", to))
    sys.exit(code)


def provider_page(page):
    if url not in st.get("pages", {}):
        answer(status=0, code=6)
    page = st["pages"][url]
    answer(status=page) if isinstance(page, int) else answer(page)


if any(re.match("MR_INSTALL_.*(PASSWORD|SECRET)$", name) for name in os.environ):
    print("a secret answer was handed on to curl", file=sys.stderr)
    sys.exit(95)

if url.endswith("/oauth2/v2.0/token"):
    call["secret_sha256"] = hashlib.sha256(sys.stdin.buffer.read()).hexdigest()
    answers = st.setdefault("microsoft", ["ok"])
    said = answers.pop(0) if len(answers) > 1 else answers[0]
    with open(os.environ["FAKE_STATE"], "w") as f:
        json.dump(st, f)
    if said == "ok":
        answer('{"token_type":"Bearer","expires_in":3599,"access_token":"eyJ0.a-token.x"}')
    if said == "silent":
        answer(status=0, code=28)
    answer('{"error":"invalid_client","error_description":"AADSTS%s: no.","error_codes":[%s],"timestamp":"x"}' % (said, said), 401)

if url.endswith("&prompt=none"):
    provider = "entra" if "login.microsoftonline.com" in url else "google"
    known = st.get("knows_address", {}).get(provider)
    if known is True:
        answer(status=302, to=parse_qs(urlsplit(url).query)["redirect_uri"][0] + "?error=login_required")
    if known is None:
        answer("<html>Sign in</html>")
    if provider == "entra":
        answer("<html>AADSTS50058: A silent sign-in request was sent but no user is signed in.</html>")
    why = b"\n\x0einvalid_client\x12\x1fThe OAuth client" if known == "no app" else b"\n\x15redirect_uri_mismatch\x12\xb0\x01You cannot"
    why = base64.b64encode(why).decode()
    answer(status=302, to="https://accounts.google.com/signin/oauth/error?authError=" + quote(why))

if not url.startswith(tuple("https://" + name + "/" for name in os.environ["FAKE_HOST"].split())):
    if url.endswith("/openid-configuration") or "metadata" in url:
        provider_page(url)
    if os.environ.get("FAKE_SLOW_NETWORK"):
        time.sleep(0.3)
    note()
    sys.exit(0)  # the build's download sites

config = sys.stdin.read() if "--config" in args else ""
call["config_has_header"] = "Authorization" in config
if st.get("https_down"):
    answer(status=0, code=7)
if "/login/" in url:
    here = url.split("/login/")[0]
    provider = url.rsplit("/", 1)[1]
    address = {"azure": app.get("AZURE_AD_REDIRECT_URI"), "google": here + "/login/google/authorized"}.get(provider)
    client = app.get({"azure": "AZURE_AD_CLIENT_ID", "google": "GOOGLE_SSO_CLIENT_ID", "oidc": "OIDC_SSO_CLIENT_ID",
                      "saml": "SAML_IDP_METADATA_URL"}[provider])
    site = {"azure": "https://login.microsoftonline.com/%s/oauth2/v2.0/authorize" % app.get("AZURE_AD_TENANT_ID"),
            "google": "https://accounts.google.com/o/oauth2/v2/auth"}.get(provider, "https://sign-in.other-site.edu/start")
    if not client or provider in st.get("sign_in_broken", []):
        answer(status=302, to=here + "/login?error=SSO+provider+discovery+failed")
    answer(status=302, to=site + "?" + urlencode({"client_id": client, "redirect_uri": address}))
status = 200
if url.endswith("/api/admin/nodes"):
    m = re.search(r'Authorization: Bearer (\S+)"', config)
    status = 200 if m and m.group(1) == st.get("admin_key") else 401
answer(status=status)
'''

FAKE_SUDO = """#!/bin/bash
[ "$1" = "-n" ] && shift
export VIA_SUDO=1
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
        _write_exe(self.bin / "openssl", f'#!/bin/bash\nexec "{OPENSSL}" "$@"\n')
        _write_exe(self.bin / "ss", '#!/bin/bash\nprintf "%s" "${FAKE_SS:-}"\n')
        _write_exe(self.bin / "getent", "#!/bin/bash\nexit 0\n")
        _write_exe(self.bin / "df", '#!/bin/bash\necho "Filesystem 1024-blocks Used Available Capacity Mounted"\n'
                                    'echo "fake 2000000000 0 ${FAKE_DF_KB:-900000000} 0% /"\n')
        _write_exe(self.bin / "hostname", '#!/bin/bash\necho "${FAKE_HOSTNAME:-gateway.mindrouter-test.edu}"\n')
        _write_exe(self.bin / "ip", '#!/bin/bash\n[ -z "$FAKE_IP" ] || echo "1.1.1.1 via 10.0.0.1 dev eth0 src $FAKE_IP uid 0"\n')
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

    def wait_until_slow(self, start, timeout=20):
        """Waits until docker is in the middle of a call it was told to be slow at."""
        end = time.monotonic() + timeout
        while not any(c.get("slow", "").startswith(start) for c in self.calls()):
            assert time.monotonic() < end, f"no slow call {start!r}"
            time.sleep(0.02)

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

    def dialog(self, *args, env=None, argv=None):
        """The installer on a terminal. The caller types the answers."""
        argv = argv or ["bash", str(self.repo / "install.sh"), "--no-banner", *args]
        return Dialog(argv, self.repo, {**self.env, **(env or {})})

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


class Dialog:
    """A program on a pseudo-terminal: say what to wait for, then type."""

    def __init__(self, argv, cwd, env):
        self.master, self.slave = os.openpty()
        os.set_blocking(self.master, False)
        self.out, self.pos = "", 0

        def on_terminal():
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)           # so that Ctrl-C and /dev/tty work
            signal.signal(signal.SIGINT, signal.SIG_DFL)   # ignored when the tests run in the background
        self.process = subprocess.Popen(argv, cwd=cwd, env=env, stdin=self.slave, stdout=self.slave,
                                        stderr=self.slave, start_new_session=True, preexec_fn=on_terminal)

    def _read(self, wait):
        if not select.select([self.master], [], [], wait)[0]:
            return False
        try:
            data = os.read(self.master, 65536)
        except OSError:
            return False
        self.out += data.decode("utf-8", "replace")
        return bool(data)

    def expect(self, text, timeout=20):
        """Waits for text after what was expected before."""
        end = time.monotonic() + timeout
        while text not in self.out[self.pos:]:
            if not self._read(0.05) and (self.process.poll() is not None or time.monotonic() > end):
                pytest.fail(f"waited for {text!r}, but got:\n{self.out[self.pos:]}")
        self.pos = self.out.index(text, self.pos) + len(text)

    def type(self, text):
        os.write(self.master, text.encode())

    def answer(self, question, text=""):
        self.expect(question)
        self.type(text + "\n")

    def echo(self):
        """Does the terminal show what is typed?"""
        return bool(termios.tcgetattr(self.slave)[3] & termios.ECHO)

    def hang_up(self):
        """Closes the terminal, as when a connection breaks: the login shell
        passes the signal on to all that runs in it."""
        os.killpg(self.process.pid, signal.SIGHUP)
        os.close(self.slave)
        os.close(self.master)
        return self.process.wait(timeout=30)

    def end(self, timeout=40):
        """Waits for the program to end, and returns its exit status."""
        stop = time.monotonic() + timeout
        while self.process.poll() is None and time.monotonic() < stop:
            self._read(0.02)
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            pytest.fail("it still waits for something:\n" + self.out[-1500:])
        while self._read(0.01):
            pass
        os.close(self.master)
        os.close(self.slave)
        return self.process.returncode


def copy_back(tmp_path_factory, host):
    """For one installed host that many tests share: a function that puts it back."""
    saved = tmp_path_factory.mktemp("saved") / "copy"
    shutil.copytree(host.tmp, saved, symlinks=True)

    def back():
        shutil.rmtree(host.tmp)
        shutil.copytree(saved, host.tmp, symlinks=True)
        host.load()
        host.log_file.unlink()
    return back


def mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def shell(host, script, env=None):
    """Runs bash with install.sh's functions loaded (main is not run)."""
    return subprocess.run(["bash", "-c", f'MR_INSTALL_SOURCED=1; . "{host.repo}/install.sh"; set +e; {script}'],
                          cwd=host.repo, env={**host.env, **(env or {})}, capture_output=True, text=True,
                          timeout=60)


def openssl(*args):
    subprocess.run(["openssl", *map(str, args)], check=True, capture_output=True)


def make_cert(host, name, cn=HOST, issuer=None, days=90):
    """A certificate and key for cn: self-signed, or signed by an authority of that name."""
    key, cert = host.tmp / f"{name}.key", host.tmp / f"{name}.crt"
    openssl("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", days, "-subj", f"/CN={cn}",
            "-addext", f"subjectAltName=DNS:{cn}", "-keyout", key, "-out", cert)
    if issuer:
        ca_cert, ca_key = make_cert(host, f"{name}-ca", cn=issuer)
        request, names = host.tmp / f"{name}.csr", host.tmp / f"{name}.ext"
        names.write_text(f"subjectAltName=DNS:{cn}\n")
        openssl("req", "-new", "-key", key, "-subj", f"/CN={cn}", "-out", request)
        openssl("x509", "-req", "-in", request, "-CA", ca_cert, "-CAkey", ca_key, "-CAcreateserial", "-days", days,
                "-extfile", names, "-out", cert)
    return cert, key
