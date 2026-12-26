############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# __main__.py: python -m backend.app.bootstrap {check,schema,admin}
#
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
#
############################################################

"""Command line for the install-time commands (see the package docstring)."""

import argparse
import asyncio
import contextlib
import getpass
import json
import os
import sys
from typing import TextIO

# Exit codes, shared by the commands so scripts can tell outcomes apart.
EXIT_OK = 0
EXIT_FAILED = 1       # check: errors found; schema: behind or missing; admin: not created
EXIT_USAGE = 2        # bad arguments or input (argparse uses 2 as well)
EXIT_EXISTS = 3       # admin: an admin (or that user) already exists, nothing changed
EXIT_SCHEMA = 4       # admin: the schema is not at this release's revision
EXIT_AHEAD = 5        # schema: a newer release migrated the database
EXIT_UNREADABLE = 6   # schema: the revision could not be read

_EPILOG = """\
exit codes:
  0  success (check: no errors; schema: current; admin: created)
  1  check: errors found; schema: behind or missing; admin: failed
  2  bad arguments or input
  3  admin: an admin or that user already exists, nothing was changed
  4  admin: the database schema is not current (run alembic upgrade head)
  5  schema: a newer release migrated the database
  6  schema: the revision could not be read (database unreachable)

Only `admin` writes to stdout: the new API key, on one line. Everything else
goes to stderr, so `key=$(... admin)` captures the key alone.
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.app.bootstrap",
        description="MindRouter install-time commands.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", metavar="{check,schema,admin}")

    check = sub.add_parser("check", help="check the configuration (needs no database)")
    check.add_argument("--json", action="store_true", help="print the findings as JSON")

    schema = sub.add_parser("schema", help="say whether the database schema matches this release")
    schema.add_argument("--json", action="store_true", help="print the result as JSON")

    admin = sub.add_parser(
        "admin",
        help="create the first admin account and print its API key",
        description=(
            "Create the first admin account and print its API key on stdout. The "
            "password is read from stdin: typed twice at a terminal, or the first "
            "line of piped input."
        ),
    )
    admin.add_argument("--username", default="admin", help="default: admin")
    admin.add_argument("--email", default="admin@mindrouter.local", help="default: admin@mindrouter.local")
    admin.add_argument("--full-name", default="Administrator", help="default: Administrator")
    admin.add_argument("--key-name", default="Bootstrap key", help="name of the API key (default: Bootstrap key)")
    return parser


def _say(message: str = "") -> None:
    print(message, file=sys.stderr, flush=True)


# --- check -------------------------------------------------------------------------


def cmd_check(args, out: TextIO) -> int:
    from backend.app.bootstrap.config_check import run_check

    findings = run_check(os.environ)
    errors = [f for f in findings if f.level == "error"]
    warnings = [f for f in findings if f.level == "warning"]
    if args.json:
        print(json.dumps({"ok": not errors, "findings": [f.as_dict() for f in findings]}, indent=2), file=out)
    else:
        for f in errors + warnings:
            print(f"  {f.level.upper():8} {f.setting}: {f.message}", file=out)
        if not findings:
            print("Configuration check: no problems found.", file=out)
        else:
            print(
                f"Configuration check: {len(errors)} error{'s' if len(errors) != 1 else ''}, "
                f"{len(warnings)} warning{'s' if len(warnings) != 1 else ''}.",
                file=out,
            )
    return EXIT_FAILED if errors else EXIT_OK


# --- schema ------------------------------------------------------------------------


def _database_url() -> str | None:
    """The configured DATABASE_URL, or None (with a message) when the settings
    do not load at all."""
    from pydantic import ValidationError

    from backend.app.settings import get_settings

    try:
        return get_settings().database_url
    except ValidationError:
        _say("The configuration is not valid; run `python -m backend.app.bootstrap check` to see why.")
        return None


_SCHEMA_EXIT = {"current": EXIT_OK, "behind": EXIT_FAILED, "missing": EXIT_FAILED,
                "ahead": EXIT_AHEAD, "unknown": EXIT_UNREADABLE}


def cmd_schema(args, out: TextIO) -> int:
    from backend.app.db.schema_version import check_schema_sync

    url = _database_url()
    if url is None:
        return EXIT_UNREADABLE
    status = check_schema_sync(url)
    if args.json:
        print(json.dumps({
            "state": status.state,
            "database": list(status.database),
            "expected": list(status.expected),
            "pending": status.pending,
            "message": status.message(),
        }, indent=2), file=out)
    else:
        print(status.message(), file=out)
    return _SCHEMA_EXIT[status.state]


# --- admin -------------------------------------------------------------------------


def read_password(stream: TextIO, prompt=getpass.getpass) -> str:
    """Typed twice at a terminal, or the first line of piped input."""
    if stream.isatty():
        first = prompt("Password for the new admin: ")
        if prompt("Repeat the password: ") != first:
            raise ValueError("the two passwords do not match")
        return first
    return stream.readline().rstrip("\r\n")


async def _create(args, password: str):
    from backend.app.bootstrap.first_admin import create_first_admin
    from backend.app.db.session import async_engine, get_async_db_context

    try:
        async with get_async_db_context() as db:
            return await create_first_admin(
                db,
                username=args.username,
                email=args.email,
                password=password,
                full_name=args.full_name,
                key_name=args.key_name,
            )
    finally:
        await async_engine.dispose()


def cmd_admin(args, out: TextIO) -> int:
    from backend.app.bootstrap.first_admin import AdminExists, BootstrapError, validate_new_admin
    from backend.app.db.schema_version import check_schema_sync

    try:
        password = read_password(sys.stdin)
        validate_new_admin(args.username, args.email, password)
    except ValueError as exc:
        _say(f"Not created: {exc}.")
        return EXIT_USAGE

    url = _database_url()
    if url is None:
        return EXIT_FAILED
    status = check_schema_sync(url)
    if status.state == "unknown":
        _say(f"Not created: {status.message()}")
        return EXIT_FAILED
    if not status.ok:
        _say(f"Not created: {status.message()}")
        return EXIT_SCHEMA

    try:
        created = asyncio.run(_create(args, password))
    except AdminExists as exc:
        _say(f"Not created: {exc}")
        return EXIT_EXISTS
    except BootstrapError as exc:
        _say(f"Not created: {exc}")
        return EXIT_FAILED
    except Exception as exc:
        # Never the exception text: a database error embeds the INSERT
        # parameters, the password hash among them.
        _say(f"Not created: unexpected {type(exc).__name__}; nothing was saved.")
        return EXIT_FAILED

    print(created.api_key, file=out, flush=True)
    _say(
        f"Created the admin account {created.username!r} (group {created.group!r}) and an API key "
        f"({created.key_prefix}...). The key is printed once and cannot be shown again; store it now."
    )
    return EXIT_OK


# --- entry point --------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command is None:
        _parser().print_help(sys.stderr)
        return EXIT_USAGE
    # Only the result goes to stdout. Anything else that prints while the
    # command runs (a log line, a library warning) is sent to stderr, so a
    # script capturing stdout gets the API key or the report and nothing else.
    out = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        if args.command == "check":
            return cmd_check(args, out)
        if args.command == "schema":
            return cmd_schema(args, out)
        return cmd_admin(args, out)


if __name__ == "__main__":
    sys.exit(main())
