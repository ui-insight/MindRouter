"""Install-time commands (2.9.125): python -m backend.app.bootstrap.

* ``check``: the configuration check, as pure functions over Settings plus
  the stack variables, and through the command line (values never printed);
* ``admin``: the first-admin command against a real (in-memory SQLite)
  schema, and its command line (only the key on stdout, exit statuses);
* ``schema``: exit statuses and output.

The package is imported inside tests: backend.app.db builds its engine from
settings at import time, which must not happen during collection.
"""

import io
import json
import sys

import pytest

GOOD_ORIGIN = "https://mindrouter.test-site.org"
DB_PASSWORD = "Db-pass-0123456789"
REDIS_PASSWORD = "Redis-pass-0123456789"
SECRET = "s" * 40


def _settings(**overrides):
    from backend.app.settings import Settings

    values = {
        "app_base_url": GOOD_ORIGIN,
        "secret_key": "k3y-" + "x" * 40,
        "database_url": f"mysql+pymysql://mindrouter:{DB_PASSWORD}@mariadb:3306/mindrouter",
        "archive_database_url": f"mysql+pymysql://mindrouter:{DB_PASSWORD}@mariadb-archive:3307/mindrouter",
        "redis_url": f"redis://:{REDIS_PASSWORD}@redis:6379/0",
        "session_cookie_secure": True,
        "session_cookie_samesite": "lax",
        "cors_origins": [GOOD_ORIGIN],
        "debug": False,
        "reload": False,
        "azure_ad_client_id": "",
        "azure_ad_tenant_id": "",
        "google_sso_client_id": "",
        "oidc_sso_issuer": "",
        "saml_sp_entity_id": "",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


ENV = {
    "MYSQL_USER": "mindrouter",
    "MYSQL_PASSWORD": DB_PASSWORD,
    "MYSQL_DATABASE": "mindrouter",
    "MYSQL_ROOT_PASSWORD": "Root-pass-0123456789",
    "REDIS_PASSWORD": REDIS_PASSWORD,
}


def _check(settings=None, env=None):
    from backend.app.bootstrap.config_check import check_settings

    return check_settings(settings or _settings(), ENV if env is None else env)


def _by_setting(findings):
    return {(f.level, f.setting) for f in findings}


# --- check: the rules ---------------------------------------------------------------------


def test_a_good_configuration_has_no_findings():
    assert _check() == []


@pytest.mark.parametrize("value", [
    "CHANGE_THIS_SECRET_KEY",
    "your-secret-key-change-in-production",
    "dev-secret-key-change-in-production",
])
def test_example_secret_keys_are_errors(value):
    assert ("error", "SECRET_KEY") in _by_setting(_check(_settings(secret_key=value)))


@pytest.mark.parametrize("value", ["x" * 31, "x" * 31 + " ", " " * 40])
def test_short_secret_key_is_an_error(value):
    assert ("error", "SECRET_KEY") in _by_setting(_check(_settings(secret_key=value)))


@pytest.mark.parametrize("value", [
    "",
    "mindrouter.test-site.org",
    "ftp://mindrouter.test-site.org",
    "https://mindrouter.test-site.org/mindrouter",
    "https://your-domain.example.com",
    "https://mindrouter.example.edu",
])
def test_unusable_base_urls_are_errors(value):
    assert ("error", "APP_BASE_URL") in _by_setting(_check(_settings(app_base_url=value)))


def test_trailing_slash_is_accepted():
    """public_base_url() strips it, so it changes nothing."""
    assert _check(_settings(app_base_url=GOOD_ORIGIN + "/")) == []


def test_plain_http_is_a_warning():
    findings = _by_setting(_check(_settings(app_base_url="http://mindrouter.test-site.org")))
    assert ("warning", "APP_BASE_URL") in findings
    assert ("error", "APP_BASE_URL") not in findings


def test_samesite_strict_is_an_error_with_sso_and_a_warning_without():
    without = _by_setting(_check(_settings(session_cookie_samesite="strict")))
    assert ("warning", "SESSION_COOKIE_SAMESITE") in without
    with_sso = _by_setting(_check(_settings(
        session_cookie_samesite="strict", azure_ad_client_id="c", azure_ad_tenant_id="t",
        azure_ad_redirect_uri=GOOD_ORIGIN + "/login/azure/authorized",
    )))
    assert ("error", "SESSION_COOKIE_SAMESITE") in with_sso


def test_samesite_none_needs_secure_cookies():
    findings = _by_setting(_check(_settings(session_cookie_samesite="none", session_cookie_secure=False)))
    assert ("error", "SESSION_COOKIE_SAMESITE") in findings


def test_insecure_cookies_on_https_is_a_warning():
    assert ("warning", "SESSION_COOKIE_SECURE") in _by_setting(_check(_settings(session_cookie_secure=False)))


def test_database_password_must_match_mysql_password():
    url = "mysql+pymysql://mindrouter:another-password-123@mariadb:3306/mindrouter"
    assert ("error", "DATABASE_URL") in _by_setting(_check(_settings(database_url=url)))


def test_database_user_and_name_must_match_the_stack():
    wrong_user = "mysql+pymysql://someone:" + DB_PASSWORD + "@mariadb:3306/mindrouter"
    wrong_db = "mysql+pymysql://mindrouter:" + DB_PASSWORD + "@mariadb:3306/other"
    assert ("error", "DATABASE_URL") in _by_setting(_check(_settings(database_url=wrong_user)))
    assert ("error", "DATABASE_URL") in _by_setting(_check(_settings(database_url=wrong_db)))


def test_an_external_database_is_not_held_to_the_stack_credentials():
    url = "mysql+pymysql://svc_mr:Other-pass-0123456@db.test-site.org:3306/mr"
    assert _check(_settings(database_url=url)) == []


def test_example_database_password_is_an_error():
    url = "mysql+pymysql://mindrouter:CHANGE_THIS_DB_PASSWORD@mariadb:3306/mindrouter"
    env = dict(ENV, MYSQL_PASSWORD="CHANGE_THIS_DB_PASSWORD")
    findings = _by_setting(_check(_settings(database_url=url), env))
    assert ("error", "DATABASE_URL") in findings and ("error", "MYSQL_PASSWORD") in findings


def test_missing_archive_url_is_a_warning():
    assert _by_setting(_check(_settings(archive_database_url=None))) == {("warning", "ARCHIVE_DATABASE_URL")}


def test_archive_url_must_use_the_archive_port():
    url = f"mysql+pymysql://mindrouter:{DB_PASSWORD}@mariadb-archive:3306/mindrouter"
    assert ("error", "ARCHIVE_DATABASE_URL") in _by_setting(_check(_settings(archive_database_url=url)))


def test_not_a_mariadb_url_is_an_error():
    assert ("error", "DATABASE_URL") in _by_setting(_check(_settings(database_url="postgresql://u:p@h/d")))
    assert ("error", "DATABASE_URL") in _by_setting(_check(_settings(database_url="not a url at all")))


def test_redis_password_must_match():
    findings = _by_setting(_check(_settings(redis_url="redis://:different@redis:6379/0")))
    assert ("error", "REDIS_URL") in findings


def test_missing_redis_url_is_a_warning():
    assert ("warning", "REDIS_URL") in _by_setting(_check(_settings(redis_url=None)))


@pytest.mark.parametrize("name", ["MYSQL_ROOT_PASSWORD", "REDIS_PASSWORD"])
@pytest.mark.parametrize("value", ["CHANGE_THIS_ROOT_PASSWORD", "root_password", "mindrouter_dev_redis"])
def test_example_stack_secrets_are_errors(name, value):
    env = dict(ENV, **{name: value})
    settings = _settings(redis_url=f"redis://:{value}@redis:6379/0") if name == "REDIS_PASSWORD" else _settings()
    assert ("error", name) in _by_setting(_check(settings, env))


def test_sso_redirect_on_another_origin_is_an_error():
    findings = _by_setting(_check(_settings(
        azure_ad_client_id="c", azure_ad_tenant_id="t",
        azure_ad_redirect_uri="https://other-site.test-site.org/login/azure/authorized",
    )))
    assert ("error", "AZURE_AD_REDIRECT_URI") in findings


def test_sso_redirect_left_at_the_example_is_an_error():
    findings = _by_setting(_check(_settings(azure_ad_client_id="c", azure_ad_tenant_id="t")))
    assert ("error", "AZURE_AD_REDIRECT_URI") in findings


@pytest.mark.parametrize("secret", [None, "", "  "])
def test_entra_without_a_client_secret_is_a_warning(secret):
    """Never an error: an install that has run like this must still upgrade."""
    entra = {"azure_ad_client_id": "c", "azure_ad_tenant_id": "t",
             "azure_ad_redirect_uri": GOOD_ORIGIN + "/login/azure/authorized"}
    findings = _check(_settings(**entra, azure_ad_client_secret=secret))
    assert _by_setting(findings) == {("warning", "AZURE_AD_CLIENT_SECRET")}
    assert _check(_settings(**entra, azure_ad_client_secret="a-secret")) == []
    assert _check(_settings(azure_ad_client_secret=secret)) == []


def test_debug_and_wildcard_cors_are_warnings():
    findings = _by_setting(_check(_settings(debug=True, reload=True, cors_origins=["*"])))
    assert {("warning", "DEBUG"), ("warning", "RELOAD"), ("warning", "CORS_ORIGINS")} <= findings


def test_the_shipped_production_example_is_all_errors_until_edited():
    """Every placeholder in .env.prod.example is caught."""
    from pathlib import Path

    example = Path(__file__).resolve().parents[4] / ".env.prod.example"
    env = {}
    for line in example.read_text().splitlines():
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key] = value
    settings = _settings(
        app_base_url=env["APP_BASE_URL"], secret_key=env["SECRET_KEY"], database_url=env["DATABASE_URL"],
        archive_database_url=env["ARCHIVE_DATABASE_URL"],
        redis_url=f"redis://:{env['REDIS_PASSWORD']}@redis:6379/0",
    )
    errors = {f.setting for f in _check(settings, env) if f.level == "error"}
    assert {"SECRET_KEY", "APP_BASE_URL", "DATABASE_URL", "ARCHIVE_DATABASE_URL",
            "MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD"} <= errors


# --- check: the command line ------------------------------------------------------------------


def _run(monkeypatch, argv, stdin=""):
    from backend.app.bootstrap.__main__ import main

    out, err = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    code = main(argv)
    return code, out.getvalue(), err.getvalue()


def _set_env(monkeypatch, **values):
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_check_command_never_prints_values(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env here
    secret_db = "Leaky-db-password-98765"
    _set_env(
        monkeypatch,
        APP_BASE_URL=GOOD_ORIGIN, SECRET_KEY="CHANGE_THIS_SECRET_KEY",
        DATABASE_URL=f"mysql+pymysql://mindrouter:{secret_db}@mariadb:3306/mindrouter",
        MYSQL_USER="mindrouter", MYSQL_PASSWORD="Different-pass-55555", MYSQL_DATABASE="mindrouter",
        REDIS_PASSWORD="Leaky-redis-11111", REDIS_URL="redis://:Leaky-redis-22222@redis:6379/0",
    )
    code, out, err = _run(monkeypatch, ["check"])
    assert code == 1
    assert "SECRET_KEY" in out and "DATABASE_URL" in out and "REDIS_URL" in out
    for secret in (secret_db, "Different-pass-55555", "Leaky-redis-11111", "Leaky-redis-22222", "CHANGE_THIS_SECRET_KEY"):
        assert secret not in out + err


def test_check_command_reports_invalid_values_without_echoing_them(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _set_env(monkeypatch, DEBUG="leaky-not-a-boolean", RUN_MIGRATIONS="")
    code, out, _ = _run(monkeypatch, ["check", "--json"])
    report = json.loads(out)
    assert code == 1 and report["ok"] is False
    assert {f["setting"] for f in report["findings"]} >= {"DEBUG", "RUN_MIGRATIONS"}
    assert "leaky-not-a-boolean" not in out


def test_check_command_exits_zero_on_a_good_configuration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _set_env(
        monkeypatch,
        APP_BASE_URL=GOOD_ORIGIN, SECRET_KEY="k3y-" + "x" * 40,
        DATABASE_URL=f"mysql+pymysql://mindrouter:{DB_PASSWORD}@mariadb:3306/mindrouter",
        ARCHIVE_DATABASE_URL=f"mysql+pymysql://mindrouter:{DB_PASSWORD}@mariadb-archive:3307/mindrouter",
        REDIS_URL=f"redis://:{REDIS_PASSWORD}@redis:6379/0", SESSION_COOKIE_SECURE="true",
        CORS_ORIGINS=json.dumps([GOOD_ORIGIN]), **ENV,
    )
    for name in ("AZURE_AD_CLIENT_ID", "GOOGLE_SSO_CLIENT_ID", "OIDC_SSO_ISSUER", "SAML_SP_ENTITY_ID", "DEBUG", "RELOAD"):
        monkeypatch.delenv(name, raising=False)
    code, out, _ = _run(monkeypatch, ["check"])
    assert code == 0, out
    assert "no problems found" in out


def test_no_subcommand_prints_help_and_exits_2(monkeypatch):
    code, out, err = _run(monkeypatch, [])
    assert code == 2 and out == "" and "check" in err


def test_help_lists_every_exit_status():
    from backend.app.bootstrap import __main__ as cli

    for code in (cli.EXIT_OK, cli.EXIT_FAILED, cli.EXIT_USAGE, cli.EXIT_EXISTS,
                 cli.EXIT_SCHEMA, cli.EXIT_AHEAD, cli.EXIT_UNREADABLE):
        assert f"\n  {code}  " in cli._EPILOG


# --- schema: the command line ------------------------------------------------------------------


@pytest.mark.parametrize("state,code", [
    ("current", 0), ("behind", 1), ("missing", 1), ("ahead", 5), ("unknown", 6),
])
def test_schema_command_exit_statuses(monkeypatch, state, code):
    from backend.app.db import schema_version

    status = schema_version.SchemaStatus(state, ("090",), ("092",), error="boom")
    monkeypatch.setattr(schema_version, "check_schema_sync", lambda url: status)
    got, out, _ = _run(monkeypatch, ["schema", "--json"])
    assert got == code
    assert json.loads(out)["state"] == state


# --- admin: the logic, against a real schema ----------------------------------------------------


pytest.importorskip("aiosqlite")


@pytest.fixture
async def db():
    from sqlalchemy import BigInteger, Integer, MetaData
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from backend.app.db.models import Base

    # SQLite numbers rows automatically only for an INTEGER primary key, and
    # admin_audit_log's is BIGINT (MariaDB numbers it either way), so build
    # the tables from a copy of the schema with INTEGER keys.
    copy = MetaData()
    for name in ("groups", "users", "quotas", "apps", "api_keys", "admin_audit_log"):
        table = Base.metadata.tables[name].to_metadata(copy)
        for column in table.primary_key.columns:
            if isinstance(column.type, BigInteger):
                column.type = Integer()

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(copy.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        yield session
    await engine.dispose()


async def _add_groups(db, admin=True):
    from backend.app.db.models import Group

    groups = [Group(name="other", display_name="Other", token_budget=100_000, rpm_limit=30)]
    if admin:
        groups.append(Group(name="admin", display_name="Admin", token_budget=0, rpm_limit=1000, is_admin=True))
    db.add_all(groups)
    await db.flush()
    return {g.name: g for g in groups}


async def _create(db, **overrides):
    from backend.app.bootstrap.first_admin import create_first_admin

    args = {"username": "admin", "email": "admin@mindrouter.local", "password": "a-long-password-123"}
    args.update(overrides)
    return await create_first_admin(db, **args)


@pytest.mark.asyncio
async def test_creates_the_admin_with_quota_key_and_audit_entry(db):
    import hashlib

    from sqlalchemy import select

    from backend.app.db.models import AdminAuditLog, ApiKey, Quota, User, UserRole
    from backend.app.security.api_keys import API_KEY_PREFIX
    from backend.app.security.password_hash import verify_password

    groups = await _add_groups(db)
    created = await _create(db)
    await db.commit()

    user = (await db.execute(select(User))).scalar_one()
    assert (user.username, user.role, user.group_id) == ("admin", UserRole.ADMIN, groups["admin"].id)
    assert verify_password("a-long-password-123", user.password_hash)
    assert user.last_direct_login_at is not None
    quota = (await db.execute(select(Quota))).scalar_one()
    assert (quota.user_id, quota.rpm_limit_override) == (user.id, None)  # follows the group
    key = (await db.execute(select(ApiKey))).scalar_one()
    assert created.api_key.startswith(API_KEY_PREFIX)
    assert key.key_sha256 == hashlib.sha256(created.api_key.encode()).hexdigest()
    assert key.user_id == user.id and key.name == "Bootstrap key"
    audit = (await db.execute(select(AdminAuditLog))).scalar_one()
    assert (audit.action, audit.entity_id, audit.after_value["created_by"]) == ("user.create", str(user.id), "bootstrap")
    assert created.api_key not in json.dumps(audit.after_value)


@pytest.mark.asyncio
async def test_refuses_when_any_admin_exists(db):
    from sqlalchemy import func, select

    from backend.app.bootstrap.first_admin import AdminExists
    from backend.app.db.models import ApiKey, User

    await _add_groups(db)
    await _create(db)
    await db.commit()
    with pytest.raises(AdminExists, match="already exists"):
        await _create(db, username="second", email="second@test-site.org")
    await db.rollback()
    assert (await db.execute(select(func.count(User.id)))).scalar_one() == 1
    assert (await db.execute(select(func.count(ApiKey.id)))).scalar_one() == 1


@pytest.mark.asyncio
async def test_refuses_a_taken_name_or_email(db):
    from backend.app.bootstrap.first_admin import AdminExists
    from backend.app.db.models import User

    groups = await _add_groups(db)
    db.add(User(username="admin", email="someone@test-site.org", group_id=groups["other"].id))
    await db.flush()
    with pytest.raises(AdminExists, match="named 'admin'"):
        await _create(db)
    with pytest.raises(AdminExists, match="email"):
        await _create(db, username="root", email="someone@test-site.org")


@pytest.mark.asyncio
async def test_needs_an_admin_group(db):
    from backend.app.bootstrap.first_admin import BootstrapError

    await _add_groups(db, admin=False)
    with pytest.raises(BootstrapError, match="alembic upgrade head"):
        await _create(db)


@pytest.mark.parametrize("username,email,password,words", [
    ("", "a@b.c", "a-long-password-123", "username"),
    ("has space", "a@b.c", "a-long-password-123", "username"),
    ("admin", "no-at-sign", "a-long-password-123", "email"),
    ("admin", "a@b.c", "", "empty"),
    ("admin", "a@b.c", "            ", "empty"),
    ("admin", "a@b.c", "short-pass1", "at least 12"),
    ("admin", "a@b.c", "x" * 1025, "at most"),
])
def test_input_validation(username, email, password, words):
    from backend.app.bootstrap.first_admin import validate_new_admin

    with pytest.raises(ValueError, match=words):
        validate_new_admin(username, email, password)


# --- admin: the command line ----------------------------------------------------------------------


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_password_from_a_pipe_is_the_first_line():
    from backend.app.bootstrap.__main__ import read_password

    assert read_password(io.StringIO("pass word 123456\r\nsecond line\n")) == "pass word 123456"


def test_password_at_a_terminal_is_asked_twice():
    from backend.app.bootstrap.__main__ import read_password

    answers = iter(["same-password-1", "same-password-1"])
    assert read_password(_Tty(), prompt=lambda _p: next(answers)) == "same-password-1"
    answers = iter(["one-password-11", "other-password-2"])
    with pytest.raises(ValueError, match="do not match"):
        read_password(_Tty(), prompt=lambda _p: next(answers))


@pytest.fixture
def admin_cli(monkeypatch):
    """The admin command with the database parts replaced."""
    from backend.app.bootstrap import __main__ as cli
    from backend.app.bootstrap.first_admin import CreatedAdmin
    from backend.app.db import schema_version

    state = {"schema": "current", "result": None}
    monkeypatch.setattr(
        schema_version, "check_schema_sync",
        lambda url: schema_version.SchemaStatus(state["schema"], ("092",), ("092",), error="refused"),
    )

    async def _fake_create(args, password):
        state["password"] = password
        if isinstance(state["result"], BaseException):
            raise state["result"]
        return state["result"] or CreatedAdmin(1, args.username, "admin", "mr2_" + "k" * 43, "mr2_kkkkkkkk")

    monkeypatch.setattr(cli, "_create", _fake_create)
    return state


def test_admin_prints_only_the_key(monkeypatch, admin_cli):
    code, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
    assert code == 0
    assert out == "mr2_" + "k" * 43 + "\n"
    assert "Created the admin account 'admin'" in err
    assert "a-long-password-123" not in out + err
    assert admin_cli["password"] == "a-long-password-123"


def test_admin_bad_password_exits_2_before_touching_the_database(monkeypatch, admin_cli):
    admin_cli["schema"] = "unknown"  # would be exit 1 if reached
    code, out, err = _run(monkeypatch, ["admin"], stdin="short\n")
    assert (code, out) == (2, "")
    assert "at least 12" in err


@pytest.mark.parametrize("schema,code", [("missing", 4), ("behind", 4), ("ahead", 4), ("unknown", 1)])
def test_admin_needs_a_current_schema(monkeypatch, admin_cli, schema, code):
    admin_cli["schema"] = schema
    got, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
    assert (got, out) == (code, "")
    assert "Not created" in err


def test_admin_exists_exits_3(monkeypatch, admin_cli):
    from backend.app.bootstrap.first_admin import AdminExists

    admin_cli["result"] = AdminExists("1 admin account already exists; nothing was changed.")
    code, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
    assert (code, out) == (3, "")
    assert "nothing was changed" in err


def test_admin_unexpected_error_never_echoes_its_text(monkeypatch, admin_cli):
    """A database error embeds the INSERT parameters, the password hash
    among them."""
    admin_cli["result"] = RuntimeError("INSERT ... parameters: ('$argon2id$v=19$leaky-hash')")
    code, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
    assert (code, out) == (1, "")
    assert "RuntimeError" in err and "argon2" not in err


def test_admin_output_stays_clean_when_something_prints(monkeypatch, admin_cli):
    """A stray print (a library warning, an unconfigured logger) during the
    command goes to stderr, so a script capturing stdout gets the key only."""
    from backend.app.bootstrap import __main__ as cli
    from backend.app.bootstrap.first_admin import CreatedAdmin

    async def _noisy(args, password):
        print("some library chatter")
        return CreatedAdmin(1, "admin", "admin", "mr2_" + "q" * 43, "mr2_qqqqqqqq")

    monkeypatch.setattr(cli, "_create", _noisy)
    code, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
    assert code == 0 and out == "mr2_" + "q" * 43 + "\n"
    assert "some library chatter" in err


def test_schema_and_admin_point_to_check_when_the_settings_do_not_load(monkeypatch, tmp_path):
    """An invalid setting (here a boolean that is not one) gives a pointer to
    `check`, not a traceback."""
    from backend.app.settings import get_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DEBUG", "not-a-boolean")
    get_settings.cache_clear()
    try:
        code, out, err = _run(monkeypatch, ["schema"])
        assert (code, out) == (6, "") and "bootstrap check" in err
        code, out, err = _run(monkeypatch, ["admin"], stdin="a-long-password-123\n")
        assert (code, out) == (1, "") and "bootstrap check" in err
    finally:
        monkeypatch.delenv("DEBUG")
        get_settings.cache_clear()
