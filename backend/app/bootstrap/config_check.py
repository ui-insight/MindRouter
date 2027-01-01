############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# config_check.py: check a production configuration before it is used
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Check the settings a production install runs with.

Run it in a one-off container, before anything else starts, so a mistake is
reported in plain words instead of as a crash loop or a login that fails at
the identity provider::

    docker compose -f docker-compose.prod.yml run --rm --no-deps app \\
        python -m backend.app.bootstrap check

It reads the same environment the app does (the stack's ``.env``). Errors are
values that will break the install or leave it insecure; warnings are values
that work but are probably not what you want. Values are never printed, only
the names of the settings, so the output is safe to paste into a ticket.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

# Example values this repository ships, in .env.example, .env.prod.example,
# docker-compose.yml's fallbacks and settings.py's defaults. A production
# install that still uses one runs with a publicly known secret.
KNOWN_EXAMPLE_VALUES = frozenset({
    "dev-secret-key-change-in-production",
    "your-secret-key-change-in-production",
    "root_password",
    "mindrouter_password",
    "archive_password",
    "archive_root_password",
    "mindrouter_dev_redis",
    "changeme",
})
_PLACEHOLDER_MARKERS = ("change_this", "change-this", "change-in-production", "changeme", "change_me")

# Reserved for documentation (RFC 2606); never a real deployment's hostname.
_EXAMPLE_DOMAINS = ("example.com", "example.edu", "example.org", "example.net")

_SAMESITE_VALUES = ("lax", "strict", "none")


@dataclass(frozen=True)
class Finding:
    level: str  # "error" or "warning"
    setting: str
    message: str

    def as_dict(self) -> dict[str, str]:
        return {"level": self.level, "setting": self.setting, "message": self.message}


def is_placeholder(value: str | None) -> bool:
    """True for an example or placeholder value shipped with MindRouter."""
    if not value:
        return False
    lowered = value.strip().lower()
    return lowered in KNOWN_EXAMPLE_VALUES or any(m in lowered for m in _PLACEHOLDER_MARKERS)


def _is_example_host(host: str) -> bool:
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in _EXAMPLE_DOMAINS)


def _origin(url: str) -> str | None:
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        return None
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def _parse_db_url(value: str):
    from sqlalchemy.engine import make_url

    return make_url(value)


class _Checker:
    def __init__(self) -> None:
        self.findings: list[Finding] = []

    def error(self, setting: str, message: str) -> None:
        self.findings.append(Finding("error", setting, message))

    def warning(self, setting: str, message: str) -> None:
        self.findings.append(Finding("warning", setting, message))


def _check_secret_key(c: _Checker, settings) -> None:
    key = (settings.secret_key or "").strip()  # as create_app() measures it
    if is_placeholder(key):
        c.error("SECRET_KEY", "is an example value. Generate one: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    elif len(key) < 32:
        c.error("SECRET_KEY", f"is {len(key)} characters; the app refuses to start with fewer than 32.")


def _check_base_url(c: _Checker, settings) -> str | None:
    """Check APP_BASE_URL; return its origin when it is usable."""
    value = (settings.app_base_url or "").strip()
    if not value:
        c.error("APP_BASE_URL", "is empty: every SSO login is refused until it names this site's public origin.")
        return None
    parts = urlsplit(value)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        c.error("APP_BASE_URL", "must be an origin such as https://mindrouter.example.edu (scheme and host).")
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        c.error("APP_BASE_URL", "must be the scheme and host only, with no path, query or fragment.")
    if _is_example_host(parts.hostname):
        c.error("APP_BASE_URL", f"still names the example host {parts.hostname}; use this site's own hostname.")
    if parts.scheme == "http":
        c.warning("APP_BASE_URL", "uses http: SAML sign-in needs HTTPS, and session cookies sent over plain HTTP can be read on the network.")
    return _origin(value)


def _check_cookies(c: _Checker, settings, origin: str | None) -> None:
    samesite = (settings.session_cookie_samesite or "").lower()
    if samesite not in _SAMESITE_VALUES:
        c.error("SESSION_COOKIE_SAMESITE", "must be lax, strict or none.")
    elif samesite == "strict":
        level = c.error if settings.sso_enabled else c.warning
        level("SESSION_COOKIE_SAMESITE", "is strict: browsers drop the session cookie on the redirect back from an identity provider, so SSO logins end on the login page. Use lax.")
    elif samesite == "none" and not settings.session_cookie_secure:
        c.error("SESSION_COOKIE_SAMESITE", "is none, which browsers accept only with SESSION_COOKIE_SECURE=true.")
    if origin and origin.startswith("https://") and not settings.session_cookie_secure:
        c.warning("SESSION_COOKIE_SECURE", "is false on an HTTPS site; set it to true so session cookies are never sent over plain HTTP.")


def _check_db_url(c: _Checker, setting: str, value: str | None, env: Mapping[str, str], archive: bool) -> None:
    if not value:
        if archive:
            c.warning(setting, "is not set: nothing is archived, and expired requests, audit content and chats are deleted when the retention period ends.")
        else:
            c.error(setting, "is not set.")
        return
    try:
        url = _parse_db_url(value)
    except Exception:
        c.error(setting, "is not a valid database URL (expected mysql+pymysql://user:password@host:port/database).")
        return
    if not url.drivername.startswith(("mysql", "mariadb")):
        c.error(setting, f"uses the {url.drivername} driver; MindRouter needs MariaDB (mysql+pymysql://...).")
    if is_placeholder(url.password):
        c.error(setting, "contains an example password.")
    # The stack creates its database users from MYSQL_USER / MYSQL_PASSWORD /
    # MYSQL_DATABASE (the archive service too, in docker-compose.prod.yml),
    # so the URL must agree with them when it names the same user.
    mysql_user = env.get("MYSQL_USER")
    mysql_password = env.get("MYSQL_PASSWORD")
    mysql_database = env.get("MYSQL_DATABASE")
    stack_host = url.host == ("mariadb-archive" if archive else "mariadb")
    if mysql_user and url.username == mysql_user:
        if mysql_password is not None and url.password != mysql_password:
            c.error(setting, "has a different password from MYSQL_PASSWORD, so the app cannot log in to the database the stack creates.")
        if stack_host and mysql_database and url.database != mysql_database:
            c.error(setting, f"names database {url.database!r}, but the stack creates {mysql_database!r} (MYSQL_DATABASE).")
    elif mysql_user and stack_host and url.username != mysql_user:
        c.error(setting, f"logs in as {url.username!r}, but the stack creates the user {mysql_user!r} (MYSQL_USER).")
    if archive and url.host == "mariadb-archive" and url.port != 3307:
        c.error(setting, "must use port 3307: the archive service listens there (mariadb/archive.cnf).")


def _check_stack_secrets(c: _Checker, settings, env: Mapping[str, str]) -> None:
    for name in ("MYSQL_ROOT_PASSWORD", "MYSQL_PASSWORD", "REDIS_PASSWORD"):
        if is_placeholder(env.get(name)):
            c.error(name, "is an example value. Generate one: python3 -c \"import secrets; print(secrets.token_urlsafe(32))\"")
    redis_url = settings.redis_url
    if not redis_url:
        c.warning("REDIS_URL", "is not set: rate limits, quotas and queues are kept per worker process instead of shared.")
        return
    redis_password = env.get("REDIS_PASSWORD")
    url_password = urlsplit(redis_url).password
    if redis_password and url_password is not None and url_password != redis_password:
        c.error("REDIS_URL", "has a different password from REDIS_PASSWORD, which redis-server is started with.")
    elif is_placeholder(url_password):
        c.error("REDIS_URL", "contains an example password.")


def _check_sso(c: _Checker, settings, origin: str | None) -> None:
    uris = []
    if settings.azure_ad_enabled:
        uris.append(("AZURE_AD_REDIRECT_URI", settings.azure_ad_redirect_uri))
        if not (settings.azure_ad_client_secret or "").strip():
            # Not an error: the install works, and an upgrade must not stop here.
            c.warning("AZURE_AD_CLIENT_SECRET", "is not set: nobody can sign in with Microsoft Entra without it.")
    if settings.google_sso_enabled and settings.google_sso_redirect_uri:
        uris.append(("GOOGLE_SSO_REDIRECT_URI", settings.google_sso_redirect_uri))
    if settings.oidc_sso_enabled and settings.oidc_sso_redirect_uri:
        uris.append(("OIDC_SSO_REDIRECT_URI", settings.oidc_sso_redirect_uri))
    if settings.saml_sso_enabled and settings.saml_sp_acs_url:
        uris.append(("SAML_SP_ACS_URL", settings.saml_sp_acs_url))
    for name, uri in uris:
        uri_origin = _origin(uri or "")
        host = urlsplit(uri or "").hostname or ""
        if uri_origin is None:
            c.error(name, "is not an absolute URL.")
        elif _is_example_host(host):
            c.error(name, f"still names the example host {host}.")
        elif origin and uri_origin != origin:
            c.error(name, "is on a different origin from APP_BASE_URL; the identity provider will reject the login (redirect URI mismatch).")


def _check_misc(c: _Checker, settings) -> None:
    if settings.debug:
        c.warning("DEBUG", "is true; set it to false in production.")
    if settings.reload:
        c.warning("RELOAD", "is true; set it to false in production.")
    origins = list(settings.cors_origins or [])
    if "*" in origins:
        c.warning("CORS_ORIGINS", "allows any origin (*); list this site's origin instead.")
    for value in origins:
        host = urlsplit(value).hostname or ""
        if host and _is_example_host(host):
            c.warning("CORS_ORIGINS", f"lists the example host {host}.")
            break


def check_settings(settings, env: Mapping[str, str]) -> list[Finding]:
    """Check loaded Settings plus the stack variables in ``env``."""
    c = _Checker()
    _check_secret_key(c, settings)
    origin = _check_base_url(c, settings)
    _check_cookies(c, settings, origin)
    _check_db_url(c, "DATABASE_URL", settings.database_url, env, archive=False)
    _check_db_url(c, "ARCHIVE_DATABASE_URL", settings.archive_database_url, env, archive=True)
    _check_stack_secrets(c, settings, env)
    _check_sso(c, settings, origin)
    _check_misc(c, settings)
    return c.findings


def validation_findings(exc) -> list[Finding]:
    """Turn a pydantic ValidationError into findings, without the values."""
    findings = []
    for err in exc.errors():
        loc = err.get("loc") or ("settings",)
        setting = str(loc[0]).upper()
        findings.append(Finding("error", setting, f"is not valid: {err.get('msg', 'invalid value')}."))
    return findings


def run_check(env: Mapping[str, str]) -> list[Finding]:
    """Load the settings from the environment and check them."""
    from pydantic import ValidationError

    from backend.app.settings import Settings

    try:
        settings = Settings()
    except ValidationError as exc:
        return validation_findings(exc)
    return check_settings(settings, env)
