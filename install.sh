#!/usr/bin/env bash
# MindRouter installer: installs, adopts or upgrades the production stack
# (docker-compose.prod.yml) on one gateway host.
#
#   ./install.sh                  install; adopt a manual install; or upgrade
#   ./install.sh --sso            set up or change sign-in and groups
#   ./install.sh --reconfigure    change the hostname, certificate or LibreOffice
#   ./install.sh --status         show what is installed and whether it is healthy
#   ./install.sh --help           all options
#
# Reference: docs/installer.md. Works with bash 3.2 and later.

set -euo pipefail

MR_SCRIPT="${BASH_SOURCE[0]}"
START_DIR="$PWD"
REPO_DIR="$(cd "$(dirname "$MR_SCRIPT")" && pwd)"
COMPOSE_NAME="docker-compose.prod.yml"
ENV_FILE="$REPO_DIR/.env"
LEGACY_ENV_FILE="$REPO_DIR/.env.prod"
EXAMPLE_FILE="$REPO_DIR/.env.prod.example"
STATE_FILE="$REPO_DIR/.install-state"
KEY_FILE="$REPO_DIR/.admin_api_key"
LOG_FILE_PATH="$REPO_DIR/.install.log"
CONFIG_BACKUPS="$REPO_DIR/.install-backups"
SSL_DIR="$REPO_DIR/nginx/ssl"
DEFAULT_DATA_DIR="/srv/mindrouter"
DEFAULT_ADMIN_EMAIL="admin@mindrouter.local"
WAIT_SECONDS="${MR_INSTALL_WAIT_SECONDS:-600}"

# Exit statuses
EXIT_FAILED=1      # a step failed
EXIT_USAGE=2       # bad option or missing answer
EXIT_PREFLIGHT=3   # this host is not ready
EXIT_REFUSED=4     # refused: would lose data, downgrade, or overwrite changes
EXIT_VERIFY=5      # installed, but the checks afterwards failed

# --- the settings table ---------------------------------------------------------
#
# Every key in .env.prod.example and every ${VARIABLE} in
# docker-compose.prod.yml is listed once (a test enforces this):
#   fixed      always this value
#   asked      from a question
#   generated  a new random secret on install; kept on every later run
#   derived    computed from the answers (rule in the third column)
#   default    the example's value, unless an existing install set one
#   project    the Compose project name
#   never      the installer does not write it (an existing value is kept)
# An existing value always wins, except for fixed keys.

settings_table() {
  cat <<'EOF'
# BEGIN SETTINGS TABLE
COMPOSE_FILE                     fixed      docker-compose.prod.yml
COMPOSE_PROJECT_NAME             project
APP_BASE_URL                     derived    url
UVICORN_WORKERS                  default
INSTALL_LIBREOFFICE              asked      libreoffice
DATABASE_URL                     derived    db_url
DATABASE_POOL_SIZE               default
DATABASE_MAX_OVERFLOW            default
RUN_MIGRATIONS                   never
ARCHIVE_DATABASE_URL             derived    archive_db_url
MYSQL_ROOT_PASSWORD              generated
MYSQL_DATABASE                   default
MYSQL_USER                       default
MYSQL_PASSWORD                   generated
MARIADB_IMAGE_TAG                default
REDIS_PASSWORD                   generated
RATE_LIMIT_LOCAL_FALLBACK        default
SECRET_KEY                       generated
SESSION_COOKIE_SECURE            default
SESSION_COOKIE_HTTPONLY          default
SESSION_COOKIE_SAMESITE          default
ENABLE_API_DOCS                  default
CORS_ORIGINS                     derived    cors
CSRF_TRUSTED_ORIGINS             default
IMAGE_URL_BLOCK_PRIVATE          default
IMAGE_URL_ALLOWED_SCHEMES        default
OCR_MAX_FRAMES                   default
CHAT_UPLOAD_MAX_UNCOMPRESSED_MB  default
MAX_COMPLETIONS_N                default
LOGIN_MAX_ATTEMPTS_PER_WINDOW    default
LOGIN_ATTEMPT_WINDOW_SECONDS     default
TOKENIZE_MAX_INPUT_CHARS         default
AZURE_AD_CLIENT_ID               default
AZURE_AD_CLIENT_SECRET           default
AZURE_AD_TENANT_ID               default
AZURE_AD_REDIRECT_URI            derived    azure_redirect
AZURE_AD_DEFAULT_GROUP           default
SAML_SP_ENTITY_ID                default
SAML_IDP_METADATA_URL            default
SAML_DISPLAY_NAME                default
SAML_DEFAULT_GROUP               default
OIDC_SSO_ISSUER                  default
OIDC_SSO_CLIENT_ID               default
OIDC_SSO_CLIENT_SECRET           default
OIDC_SSO_DISPLAY_NAME            default
OIDC_SSO_DEFAULT_GROUP           default
GOOGLE_SSO_CLIENT_ID             default
GOOGLE_SSO_CLIENT_SECRET         default
GOOGLE_SSO_HOSTED_DOMAIN         default
GOOGLE_SSO_DEFAULT_GROUP         default
ARTIFACT_HOST_PATH               derived    path:artifacts
CHAT_FILES_HOST_PATH             derived    path:chat_files
VIDEO_HOST_PATH                  derived    path:video
MESH_HOST_PATH                   derived    path:mesh
LOG_HOST_PATH                    derived    path:logs
MARIADB_HOST_PATH                derived    path:mariadb
ARCHIVE_DB_HOST_PATH             derived    path:archive-db
SCHEDULER_FAIRNESS_WINDOW        default
SCHEDULER_DEPRIORITIZE_THRESHOLD default
BACKEND_POLL_INTERVAL            default
BACKEND_HEALTH_TIMEOUT           default
BACKEND_UNHEALTHY_THRESHOLD      default
BACKEND_REQUEST_TIMEOUT          default
LOG_LEVEL                        default
LOG_FORMAT                       default
LOG_FILE                         default
AUDIT_LOG_ENABLED                default
AUDIT_LOG_PROMPTS                default
AUDIT_LOG_RESPONSES              default
DEBUG                            default
RELOAD                           default
# END SETTINGS TABLE
EOF
}

# Where each host directory is mounted (service, target, variable, default),
# as in docker-compose.prod.yml (a test checks they agree). "volume:" means a
# named Docker volume.
mount_table() {
  cat <<'EOF'
app /data/artifacts ARTIFACT_HOST_PATH /opt/mindrouter/artifacts
app /data/chat_files CHAT_FILES_HOST_PATH /opt/mindrouter/chat_files
app /data/video VIDEO_HOST_PATH /opt/mindrouter/video
app /data/mesh MESH_HOST_PATH /opt/mindrouter/mesh
app /var/log/mindrouter LOG_HOST_PATH /opt/mindrouter/logs
mariadb /var/lib/mysql MARIADB_HOST_PATH volume:mariadb_data
mariadb-archive /var/lib/mysql ARCHIVE_DB_HOST_PATH volume:mariadb_archive_data
EOF
}

# --- output ---------------------------------------------------------------------

JSON=0
exec 3>&1 4>&2   # the screen, also while the output of a step goes to the log
say() { printf '%s\n' "$*" >&3; }
ok() { printf '  ok  %s\n' "$*" >&3; }
warn() { printf '  !!  %s\n' "$*" >&3; }
bad() { printf '  XX  %s\n' "$*" >&3; }
die() {
  local code=$1
  shift
  printf '\nError: %s\n' "$*" >&2
  if [ "$code" -eq "$EXIT_FAILED" ]; then
    case "${STOP_TEXT:-}" in
      "${CARRY_ON:--}") printf 'Fix the cause, then start ./install.sh again: it carries on from here.\n' >&2 ;;
      "Nothing is installed yet"*) printf '%s\n' "$STOP_TEXT" >&2 ;;
    esac
  fi
  [ ! -s "$LOG_FILE_PATH" ] || printf 'Details: %s\n' "$LOG_FILE_PATH" >&2
  exit "$code"
}
log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" >>"$LOG_FILE_PATH"; }

# `cmd | grep -q x` is unreliable under pipefail: grep stops at the first
# match, the writer dies on the closed pipe, and the pipeline fails although
# x was there (docker compose logs did, every time, on a real host). This
# reads all of stdin first, then matches. Takes grep's options (-x, -E).
has_line() { local all; all=$(cat); grep -q "$@" <<<"$all"; }

# Runs a command with its output in the log. On failure: the last lines of
# the log, then exit.
run_step() {  # description command...
  local desc=$1
  shift
  printf '%s... ' "$desc" >&3
  log "--- $desc: $*"
  if "$@" </dev/null >>"$LOG_FILE_PATH" 2>&1; then
    say "done"
    return 0
  fi
  say "failed"
  tail -n 25 "$LOG_FILE_PATH" | sed 's/^/    /' >&2
  die "$EXIT_FAILED" "$desc failed."
}

# --- stopping -------------------------------------------------------------------

ADMIN_UNSHOWN=0                    # 1: a generated password waits for the JSON summary
STOP_TEXT="Nothing was changed."   # what a stop means at this moment
CARRY_ON="Start ./install.sh again: it carries on from here. Details: $LOG_FILE_PATH"
UNDO_DIR=                          # the files to put back when a change fails or stops
TTY_SAVED=                         # the terminal's settings while its echo is off

stopped() {  # Ctrl-C, the end of input, a closed terminal
  set +e
  trap '' INT TERM HUP PIPE
  printf '\n\nStopped.%s\n' "${STOP_TEXT:+ $STOP_TEXT}" >&4
  exit 130
}

at_exit() {  # however the run ends
  local code=$?
  set +e
  trap '' INT TERM HUP PIPE
  [ -z "$TTY_SAVED" ] || stty "$TTY_SAVED" 2>/dev/null
  rm -f "$ENV_FILE.tmp" "$SSL_DIR/fullchain.crt.tmp" "$SSL_DIR/server.key.tmp"
  [ -z "$UNDO_DIR" ] || undo_change
  if [ "$ADMIN_UNSHOWN" -eq 1 ]; then
    printf 'The password made for admin was not shown. Set a new one: docs/installer.md, "Secrets".\n' >&4
  fi
  exit "$code"
}

# --- small helpers --------------------------------------------------------------

valid_key() { [[ $1 =~ ^[A-Z][A-Z0-9_]*$ ]]; }
setv() { valid_key "$2" || return 1; printf -v "$1_$2" '%s' "$3"; }  # prefix key value
getv() { valid_key "$2" || return 1; eval "printf '%s' \"\${$1_$2-}\""; }
hasv() { valid_key "$2" || return 1; eval "[ -n \"\${$1_$2+x}\" ]"; }

lower() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

# A value as Compose reads it: surrounding quotes removed.
unquote() {
  local v=$1
  case "$v" in \"*\") v=${v#\"}; v=${v%\"} ;; \'*\') v=${v#\'}; v=${v%\'} ;; esac
  printf '%s' "$v"
}

trim() {  # text without spaces, tabs and line ends around it
  local v=$1
  v=${v#"${v%%[![:space:]]*}"}
  printf '%s' "${v%"${v##*[![:space:]]}"}"
}

abspath() {  # path relative to where the installer was started
  case "$1" in ''|/*) printf '%s' "$1" ;; \~/*) printf '%s/%s' "${HOME:-}" "${1#*/}" ;; *) printf '%s/%s' "$START_DIR" "$1" ;; esac
}
is_yes() { case "$(lower "${1:-}")" in y|yes|true|1|on) return 0 ;; esac; return 1; }

# The value of KEY in an env file (the last line that sets it), as written.
env_get() {  # file key
  [ -f "$1" ] || return 1
  local line found=1 value=
  while IFS= read -r line || [ -n "$line" ]; do
    case "$line" in "$2="*) value=${line#*=}; found=0 ;; esac
  done <"$1"
  [ "$found" -eq 0 ] || return 1
  printf '%s' "$value"
}

in_quotes() {  # text -> BASH_REMATCH[1]: what is in the quotes; a comment may follow them
  local double='^"([^"]*)"([[:space:]]+#.*)?$' single="^'([^']*)'([[:space:]]+#.*)?\$"
  [[ $1 =~ $double ]] || [[ $1 =~ $single ]]
}

as_compose() {  # a value as it stands in .env -> what Compose makes of it
  local v
  v=$(trim "$1")
  if in_quotes "$v"; then printf '%s' "${BASH_REMATCH[1]}"; else trim "${v%% \#*}"; fi
}

env_value() { as_compose "$(env_get "$ENV_FILE" "$1" || true)"; }  # key -> its value in .env, blank when not set

# A value as .env needs it: in single quotes when Compose would change it
# otherwise. Status 1 for what .env cannot hold.
env_quote() {
  case "$1" in
    *\'*|*\\*|*[[:cntrl:]]*) return 1 ;;
    *[!A-Za-z0-9._~:/@+=,-]*) printf "'%s'" "$1" ;;
    *) printf '%s' "$1" ;;
  esac
}

# Sets keys in an env file, all in one move: replaces the last line that sets
# a key, or uncomments a "#KEY=" line, or appends. The values are written as
# they are; env_quote comes first where one may be unusual.
env_set() {  # file key value [key value...]
  local file=$1 key i line last commented lines
  shift
  lines=()
  while IFS= read -r line || [ -n "$line" ]; do lines+=("$line"); done <"$file"
  while [ $# -ge 2 ]; do
    key=$1 last='' commented=''
    for ((i = 0; i < ${#lines[@]}; i++)); do
      case "${lines[$i]}" in "$key="*) last=$i ;; "#$key="*) commented=$i ;; esac
    done
    last=${last:-${commented:-${#lines[@]}}}
    lines[last]="$key=$2"
    shift 2
  done
  if ! (umask 077 && rm -f "$file.tmp" && printf '%s\n' "${lines[@]}" >"$file.tmp") || ! mv -f "$file.tmp" "$file"; then
    die "$EXIT_FAILED" "could not write $file"
  fi
}

gen_secret() {  # 256 bits as 64 hex characters (safe inside URLs)
  openssl rand -hex 32
}

gen_password() {  # 20 letters and digits
  local p=
  while [ ${#p} -lt 20 ]; do p="$p$(openssl rand -base64 24 | tr -dc 'A-Za-z0-9')"; done
  printf '%s' "${p:0:20}"
}

# Version comparison: 0 when $1 >= $2 (numeric, dot-separated).
ver_ge() {
  local a=$1 b=$2 x y
  while [ -n "$a$b" ]; do
    x=${a%%.*}; y=${b%%.*}
    [ "$a" = "${a#*.}" ] && a= || a=${a#*.}
    [ "$b" = "${b#*.}" ] && b= || b=${b#*.}
    x=${x:-0}; y=${y:-0}
    [ "$x" -gt "$y" ] && return 0
    [ "$x" -lt "$y" ] && return 1
  done
  return 0
}

repo_version() {  # the version in pyproject.toml (of a git ref, if given)
  local text
  if [ -n "${1:-}" ]; then text=$(git -C "$REPO_DIR" show "$1:pyproject.toml" 2>/dev/null) || return 1
  else text=$(cat "$REPO_DIR/pyproject.toml"); fi
  printf '%s\n' "$text" | sed -n 's/^version = "\(.*\)"$/\1/p' | head -n 1
}

as_root() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi; }
as_root_quiet() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo -n "$@"; fi; }  # never prompts

DOCKER="docker"
compose() { $DOCKER compose -f "$REPO_DIR/$COMPOSE_NAME" --project-directory "$REPO_DIR" "$@"; }

# Variables docker-compose.prod.yml interpolates (Compose reads them from .env
# only, never from .env.prod).
compose_vars() {
  # shellcheck disable=SC2016  # a literal ${ to match
  grep -v '^[[:space:]]*#' "$REPO_DIR/$COMPOSE_NAME" | grep -o '\${[A-Z][A-Z0-9_]*' | sed 's/^\${//' | sort -u
}

valid_hostname() {
  local h=$1
  [[ $h =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] && return 0
  [[ $h =~ ^([A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}$ ]] || return 1
  case "$(lower "$h")" in localhost|localhost.*|*.localdomain|*.local) return 1 ;; esac
  case "$(lower "$h")" in example.com|*.example.com|example.edu|*.example.edu|example.org|*.example.org|example.net|*.example.net) return 1 ;; esac
  return 0
}
is_ip() { [[ $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; }

# The interface and source address of the default route (blank when unknown).
route_field() {  # dev|src
  ip -4 route get 1.1.1.1 2>/dev/null | awk -v k="$1" '{for (i = 1; i < NF; i++) if ($i == k) {print $(i + 1); exit}}'
}

# The public hostname to offer: this host's full name when it has a usable
# one, else the DNS name of its main IPv4 address (many hosts are named only
# "gateway" locally), else whatever hostname says.
default_hostname() {
  local h ip rev
  h=$(hostname -f 2>/dev/null || hostname)
  if valid_hostname "$h" && ! is_ip "$h"; then printf '%s' "$h"; return; fi
  ip=$(route_field src)
  if [ -n "$ip" ]; then
    rev=$(getent hosts "$ip" 2>/dev/null | awk '{print $2; exit}')
    if [ -n "$rev" ] && valid_hostname "$rev"; then printf '%s' "$rev"; return; fi
  fi
  printf '%s' "$h"
}

# --- options and answers --------------------------------------------------------

MODE=auto
PLAIN=1    # 1: started without an option that says what to do
REF=
NONINTERACTIVE=0
ANSWERS_FILE=
NO_BANNER=0
ASSUME_YES=0
SKIP_BACKUP=0
UPGRADE_CONTINUE=0
FROM_VERSION=
BACKUP_DIR=
RESUME=
RESUME_COMMIT=

usage() {
  cat <<EOF
Usage: ./install.sh [options]

Installs MindRouter's production stack on this host, adopts an install made
by hand from deploy/DEPLOYMENT.md, or upgrades an earlier install. It asks for
everything it needs. On a running install, at a terminal and without options,
it shows a menu: upgrade, sign-in and groups, other settings, status.

Options:
  --sso                  set up or change sign-in and groups (no upgrade)
  --reconfigure          change the hostname, certificate or LibreOffice
  --status               show the installed version, settings and health
  --ref REF              upgrade to this release tag, branch or commit
                         (default: the newest vX.Y.Z tag, when it is newer)
  --non-interactive      ask nothing: answers come from --answers or
                         MR_INSTALL_* variables, missing ones take defaults
  --answers FILE         answers file (KEY=value lines, see docs/installer.md)
  --json                 print a JSON summary on stdout (progress on stderr)
  --yes                  confirm adopting an existing install without asking
  --skip-backup          upgrade without dumping the databases first
  --no-banner            do not show the banner
  -h, --help             this help

Answers (--answers file or environment):
  MR_INSTALL_HOSTNAME        public hostname, e.g. mindrouter.your-site.edu
  MR_INSTALL_TLS_CERT        full-chain certificate (blank: the one that is in
                             nginx/ssl already, else self-signed)
  MR_INSTALL_TLS_KEY         its private key
  MR_INSTALL_DATA_DIR        data directory (default $DEFAULT_DATA_DIR)
  MR_INSTALL_ADMIN_PASSWORD  first admin's password (blank: generated)
  MR_INSTALL_ADMIN_EMAIL     first admin's email (default $DEFAULT_ADMIN_EMAIL);
                             who signs in with this address gets that account
  MR_INSTALL_LIBREOFFICE     yes or no (default yes)
  MR_INSTALL_ADOPT           yes: take over a manual install (same as --yes)

Answers for sign-in and groups, for a first install and for --sso. With --sso,
what is not given stays as it is:
  MR_INSTALL_SSO             none, entra, google, oidc or saml (one in each run)
  MR_INSTALL_ENTRA_TENANT_ID, MR_INSTALL_ENTRA_CLIENT_ID,
  MR_INSTALL_ENTRA_CLIENT_SECRET
                             of the app registration in Microsoft Entra
  MR_INSTALL_GOOGLE_CLIENT_ID, MR_INSTALL_GOOGLE_CLIENT_SECRET
  MR_INSTALL_GOOGLE_DOMAIN   the Google Workspace domain that may sign in, or
                             "anyone": everybody with a Google account
  MR_INSTALL_OIDC_ISSUER, MR_INSTALL_OIDC_CLIENT_ID,
  MR_INSTALL_OIDC_CLIENT_SECRET
                             of an OpenID Connect provider
  MR_INSTALL_SAML_METADATA_URL
                             metadata address of a SAML 2.0 identity provider
  MR_INSTALL_GROUPS          who decides about groups: mindrouter (default),
                             both (Entra rules, with exceptions) or entra
  MR_INSTALL_GROUP_RULES     "OBJECT-ID=faculty OBJECT-ID=staff": Entra group and
                             MindRouter group; the first that fits counts

Exit status: 0 done; 1 a step failed (run again to carry on); 2 a bad option
or answer; 3 this host is not ready; 4 refused, to avoid losing data or work;
5 installed but the checks afterwards failed; 130 stopped with Ctrl-C.
EOF
}

parse_args() {
  while [ $# -gt 0 ]; do
    [ "$1" = --no-banner ] || PLAIN=0
    case "$1" in
      --sso) MODE=sso ;;
      --reconfigure) MODE=reconfigure ;;
      --status) MODE=status ;;
      --ref) [ $# -ge 2 ] || die "$EXIT_USAGE" "--ref needs a value"; REF=$2; shift ;;
      --ref=*) REF=${1#--ref=} ;;
      --non-interactive) NONINTERACTIVE=1 ;;
      --answers) [ $# -ge 2 ] || die "$EXIT_USAGE" "--answers needs a file"; ANSWERS_FILE=$(abspath "$2"); shift ;;
      --answers=*) ANSWERS_FILE=$(abspath "${1#--answers=}") ;;
      --json) JSON=1 ;;
      --yes) ASSUME_YES=1 ;;
      --skip-backup) SKIP_BACKUP=1 ;;
      --no-banner) NO_BANNER=1 ;;
      --upgrade-continue) UPGRADE_CONTINUE=1 ;;      # internal: the new release finishes an upgrade
      --from) [ $# -ge 2 ] || die "$EXIT_USAGE" "--from needs a value"; FROM_VERSION=$2; shift ;;
      --backup-dir) [ $# -ge 2 ] || die "$EXIT_USAGE" "--backup-dir needs a value"; BACKUP_DIR=$2; shift ;;
      -h|--help) usage; exit 0 ;;
      *) die "$EXIT_USAGE" "unknown option: $1 (see --help)" ;;
    esac
    shift
  done
  [ "$JSON" -eq 0 ] || exec 3>&2
}

# Answers come from MR_INSTALL_* variables, then the answers file. The file
# is read as KEY=value lines, never executed.
answer() {  # name [secret] -> value, status 1 when not given
  local name="MR_INSTALL_$1" line
  if eval "[ -n \"\${$name+x}\" ]"; then eval "printf '%s' \"\${$name}\""; return 0; fi
  [ -n "$ANSWERS_FILE" ] || return 1
  local raw v bare
  raw=$(env_get "$ANSWERS_FILE" "$name") || return 1
  # As in .env: spaces around the value do not belong to it, and a '#' after a
  # space starts a comment, except between quotes.
  v=$(trim "$raw")
  if in_quotes "$v"; then printf '%s' "${BASH_REMATCH[1]}"; return 0; fi
  bare=$(trim "${raw%%[[:space:]]#*}")
  if [ "${2:-}" = secret ] && [ -n "$bare" ] && [ "$bare" != "$v" ]; then
    die "$EXIT_USAGE" "$name in $ANSWERS_FILE contains ' #'. If that belongs to the value, put the value in quotes of the kind it does not contain; if it is a comment, move it to a line of its own."
  fi
  unquote "$bare"
}

given() { [ -n "$(answer "$1" || true)" ]; }  # name: was a value given up front?

warn_unknown_answers() {  # --help has all the names
  local name known
  known=$(usage | tr -cs 'A-Z_' ' ')
  while IFS='=' read -r name _ || [ -n "$name" ]; do
    case "$(trim "$name")" in \#*) continue ;; *MR_INSTALL_*) ;; *) continue ;; esac
    case " $known " in *" $name "*) ;; *) warn "$name in $ANSWERS_FILE is not a name this installer knows (see --help; nothing before the name, and no space before the =)" ;; esac
  done <"$ANSWERS_FILE"
}

interactive() { [ "$NONINTERACTIVE" -eq 0 ]; }

# One question: the answer given up front, else what is typed, else the default.
# The check may tidy ANSWER up; when it refuses, it sets WHY. Then a typed
# answer is asked for again, and a given one ends the run. The name "-" stands
# for a question that only a person can answer.
ANSWER=
WHY=
GIVEN=0    # 1: the last answer was given up front
TYPED=0    # 1: something was typed, so a summary follows
RETYPE=0   # 1: a line of the summary changes, so given answers do not count
ask() {  # answer-name prompt default check [secret] -> ANSWER
  local status
  while :; do
    WHY='' GIVEN=0
    if [ "$1" != - ] && [ "$RETYPE" -eq 0 ]; then
      status=0
      ANSWER=$(answer "$1" "${5:-}") || status=$?
      [ "$status" -lt 2 ] || exit "$status"  # the message is out already
      [ "$status" -ne 0 ] || GIVEN=1
    fi
    if [ "$GIVEN" -eq 0 ]; then
      if interactive; then read_answer "$2" "$3" "${5:-}"; else ANSWER=; fi
    fi
    ANSWER=${ANSWER:-$3}
    case "$(trim "$ANSWER")" in
      *[[:cntrl:]]*) WHY="That contains a key such as an arrow or Tab, which does not work here. Please type it again." ;;
      *) ! "$4" || return 0 ;;
    esac
    if [ "$GIVEN" -eq 1 ] || ! interactive; then die "$EXIT_USAGE" "MR_INSTALL_$1: $WHY"; fi
    complain "$WHY"
  done
}

read_answer() {  # prompt default [secret] -> ANSWER; the end of input stops the run
  [ -t 0 ] || die "$EXIT_USAGE" "no terminal to ask on; use --non-interactive with --answers"
  TYPED=1
  if [ "${3:-}" != secret ]; then
    printf '%s: ' "$1${2:+ [$2]}" >&3
    IFS= read -r ANSWER || stopped
    ANSWER=$(trim "$ANSWER")
    return
  fi
  # The echo goes off before the prompt appears, so that nothing typed or
  # pasted at that moment is shown.
  TTY_SAVED=$(stty -g)
  stty -echo
  printf '%s: ' "$1" >&3
  IFS= read -r ANSWER || stopped
  printf '\n' >&3
  ANSWER=${ANSWER%$'\r'}
  drop_typed_ahead
}

# Throws away keys pressed or pasted before the next question appears.
drop_typed_ahead() {
  interactive && [ -t 0 ] || return 0
  [ -n "$TTY_SAVED" ] || TTY_SAVED=$(stty -g)
  stty -icanon -echo min 0 time 1
  while [ "$(dd bs=4096 count=1 2>/dev/null | wc -c)" -gt 0 ]; do :; done
  stty "$TTY_SAVED"
  TTY_SAVED=
}

complain() { local nl=$'\n'; warn "${1//$nl/$nl      }"; }

intro() {  # answer-name text: above a question, when a person will see it
  interactive || return 0
  if [ "$1" != - ] && [ "$RETYPE" -eq 0 ] && answer "$1" >/dev/null; then return 0; fi
  say ""
  say "$2"
}

# The checks: each reads ANSWER, may tidy it up, and says in WHY what is wrong.
chk_hostname() {
  ANSWER=$(lower "$ANSWER")
  ANSWER=${ANSWER#https://} ANSWER=${ANSWER#http://} ANSWER=${ANSWER%%/*}
  valid_hostname "$ANSWER" || WHY="'$ANSWER' is not a usable public hostname (a full DNS name or an IPv4 address; not localhost or an example.* domain)"
  [ -z "$WHY" ]
}

chk_certificate() {
  ANSWER=$(abspath "$ANSWER")
  [ -n "$ANSWER" ] || return 0
  if [ ! -f "$ANSWER" ] || [ ! -r "$ANSWER" ]; then WHY="cannot read the certificate $ANSWER as $(id -un)"
  elif ! openssl x509 -inform PEM -in "$ANSWER" -noout 2>/dev/null; then WHY="$ANSWER is not a PEM certificate"; fi
  [ -z "$WHY" ]
}

chk_key() {  # of the certificate $CERT
  ANSWER=$(abspath "$ANSWER")
  if [ -z "$ANSWER" ]; then WHY="the certificate needs its private key"
  elif [ ! -f "$ANSWER" ] || [ ! -r "$ANSWER" ]; then WHY="cannot read the key $ANSWER as $(id -un)"
  elif grep -q ENCRYPTED "$ANSWER"; then
    WHY="$ANSWER has a passphrase, and nobody is there to type it when nginx starts."$'\n'"Make a copy without one and enter that: openssl pkey -in $ANSWER -out NEW-FILE"
  elif ! openssl pkey -inform PEM -passin pass: -in "$ANSWER" -noout </dev/null 2>/dev/null; then WHY="$ANSWER is not a private key"
  elif ! same_key "$CERT" "$ANSWER"; then WHY="the key $ANSWER does not belong to the certificate $CERT"; fi
  [ -z "$WHY" ]
}

no_files() {  # directory: missing or empty (a disk of its own has lost+found)
  [ ! -d "$1" ] || [ -z "$({ ls -A "$1" 2>/dev/null || as_root_quiet ls -A "$1" 2>/dev/null || echo unreadable; } | sed '/^lost+found$/d')" ]
}

chk_data_dir() {
  ANSWER=${ANSWER%/}
  case "$ANSWER/" in
    "$REPO_DIR"/*) WHY="keep the data directory outside the checkout, so git cannot touch it" ;;
    *[[:space:]]#*|*[:\$\'\"\\]*) WHY="the data directory must not contain ' #', a colon, \$, quotes or backslashes" ;;  # special in .env
    /?*) ;;
    *) WHY="the data directory must be an absolute path (one that starts with /)" ;;
  esac
  local dir
  for dir in "$ANSWER/mariadb" "$ANSWER/archive-db"; do
    [ -n "$WHY" ] || no_files "$dir" || WHY="$dir is not empty. A new install cannot open a database that is there already: enter another directory."
  done
  [ -z "$WHY" ]
}

chk_password() {  # the limits of backend/app/bootstrap/first_admin.py
  [ -z "$ANSWER" ] || [ ${#ANSWER} -ge 12 ] || WHY="the admin password must have at least 12 characters"
  [ ${#ANSWER} -le 1024 ] || WHY="the admin password must have at most 1024 characters"
  [ -z "$WHY" ]
}

chk_yes_no() {
  case "$(lower "$ANSWER")" in
    y|yes|true|1|on) ANSWER=yes ;;
    n|no|false|0|off) ANSWER=no ;;
    *) WHY="Please type yes or no."; return 1 ;;
  esac
}

CHOICES=
chk_choice() {  # a number, or the word itself -> the word of CHOICES
  local word n=0
  for word in $CHOICES; do
    n=$((n + 1))
    if [ "$ANSWER" = "$n" ] || [ "$(lower "$ANSWER")" = "$(lower "$word")" ]; then ANSWER=$word; return 0; fi
  done
  WHY="Please type a number from 1 to $n."
  [ "$GIVEN" -eq 0 ] || WHY="'$ANSWER' is not one of these: $CHOICES"
  return 1
}

chk_email() {  # the rule of backend/app/bootstrap/first_admin.py
  ANSWER=$(lower "$ANSWER")
  case "$ANSWER" in
    none) ANSWER= ;;
    ''|?*@?*) ;;
    *) WHY="That is not an email address." ;;
  esac
  case "$ANSWER" in *[[:space:]]*) WHY="An email address has no spaces." ;; esac
  [ ${#ANSWER} -le 255 ] || WHY="The email address is too long."
  [ -z "$WHY" ]
}

# The checks of a provider's values. What is there already may stay as it is
# (PRESENT), and blank is for need() to judge.
PRESENT=
chk_id() {
  ANSWER=$(lower "$ANSWER")
  [ "$ANSWER" != "$(lower "$PRESENT")" ] || { ANSWER=$PRESENT; return 0; }
  case "$ANSWER" in
    common|organizations|consumers) WHY="With \"$ANSWER\" people from everywhere could sign in. Enter the ID of your own organization." ;;
    "$(getv NEW AZURE_AD_TENANT_ID)") WHY="That is the directory (tenant) ID. Another ID is needed here." ;;
    "$(getv NEW AZURE_AD_CLIENT_ID)") WHY="That is the application (client) ID. Another ID is needed here." ;;
    *) is_guid "$ANSWER" || WHY="That is not an ID. An ID looks like this: 1a2b3c4d-1111-2222-3333-444455556666" ;;
  esac
  [ -z "$WHY" ]
}
is_guid() { [[ $1 =~ ^[0-9a-fA-F]{8}(-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}$ ]]; }

chk_secret() {
  [ "$ANSWER" != "$PRESENT" ] || return 0
  ANSWER=$(trim "$ANSWER")
  if is_guid "$ANSWER" && [ "$SSO" = entra ]; then WHY='That is the "Secret ID". Copy the column "Value" next to it.'
  elif [[ $ANSWER == *\** ]] && [ "$SSO" = google ]; then WHY="Google shows only a part of this secret, with * for the rest. Make a new one there."
  elif ! env_quote "$ANSWER" >/dev/null; then WHY="The secret contains a single quote or a backslash, which .env cannot hold. Make another one at the provider."; fi
  [ -z "$WHY" ]
}

chk_text() {  # an ID of any form
  env_quote "$ANSWER" >/dev/null || WHY="That contains a single quote or a backslash."
  [ -z "$WHY" ]
}

chk_google_id() {
  case "$ANSWER" in "$PRESENT"|*.apps.googleusercontent.com) chk_text ;; *) WHY="A client ID of Google ends in .apps.googleusercontent.com"; return 1 ;; esac
}

chk_domain() {
  ANSWER=$(lower "$ANSWER") ANSWER=${ANSWER#@}
  [ "$ANSWER" = anyone ] && return 0
  valid_hostname "$ANSWER" && ! is_ip "$ANSWER" || WHY='Enter a domain such as your-site.edu, or the word "anyone".'
  [ -z "$WHY" ]
}

chk_address() {
  [ "$ANSWER" != "$PRESENT" ] || return 0
  ANSWER=${ANSWER%/.well-known/openid-configuration}
  [[ $ANSWER =~ ^https://[A-Za-z0-9.-]+(:[0-9]+)?(/[^[:space:]]*)?$ ]] && env_quote "$ANSWER" >/dev/null || WHY="The address must start with https://"
  [ -z "$WHY" ]
}

confirm() {  # prompt -> 0 for yes
  is_yes "$ASSUME_YES" && return 0
  is_yes "$(answer ADOPT 2>/dev/null || true)" && return 0
  interactive && [ -t 0 ] || return 1
  drop_typed_ahead
  read_answer "$1" "y/N"
  is_yes "$ANSWER"
}

# --- state ------------------------------------------------------------------------

state_get() { env_get "$STATE_FILE" "$1" 2>/dev/null || true; }

write_state() {  # last-run version
  local now installed_at
  now=$(date -u '+%Y-%m-%dT%H:%M:%SZ')
  installed_at=$(state_get INSTALLED_AT)
  {
    echo "# Written by install.sh. No secrets: those are in .env."
    echo "STATE_VERSION=1"
    echo "INSTALLED_VERSION=$2"
    echo "INSTALLED_AT=${installed_at:-$now}"
    echo "UPDATED_AT=$now"
    echo "LAST_RUN=$1"
    echo "HOSTNAME=$HOST"
    echo "DATA_DIR=$DATA_DIR"
    echo "CERTIFICATE=$CERT_KIND"
    echo "LIBREOFFICE=$LIBREOFFICE"
    echo "COMPOSE_PROJECT_NAME=$PROJECT"
    echo "ADOPTED=${ADOPTED:-no}"
    # Set while a run is unfinished; the next run carries on from it.
    echo "RESUME=$RESUME"
    echo "RESUME_FROM=$FROM_VERSION"
    echo "RESUME_COMMIT=$RESUME_COMMIT"
    echo "RESUME_BACKUP_DIR=$BACKUP_DIR"
    if [ "$RESUME" = install ]; then
      echo "PENDING_ADMIN_EMAIL=$ADMIN_EMAIL"
      echo "PENDING_GROUPS=$DECIDES"
      echo "PENDING_GROUP_RULES=$RULES"
    fi
  } >"$STATE_FILE.tmp"
  chmod 644 "$STATE_FILE.tmp"
  mv -f "$STATE_FILE.tmp" "$STATE_FILE"
  if [ -n "$RESUME" ]; then STOP_TEXT=$CARRY_ON; else STOP_TEXT="MindRouter is installed; only the last checks are missing."; fi
}

state_set() {  # key value: changes one line of the state; blank: takes it out
  { { grep -v "^$1=" "$STATE_FILE" || [ $? -eq 1 ]; } && { [ -z "$2" ] || echo "$1=$2"; }; } >"$STATE_FILE.tmp" || return 1
  chmod 644 "$STATE_FILE.tmp"
  mv -f "$STATE_FILE.tmp" "$STATE_FILE"
}

# --- preflight ------------------------------------------------------------------

PREFLIGHT_FAILED=0
pf_fail() { bad "$*"; PREFLIGHT_FAILED=1; }

check_os() {
  local name=unknown
  # shellcheck disable=SC1091
  if [ -r /etc/os-release ]; then name=$(. /etc/os-release && printf '%s' "${PRETTY_NAME:-$NAME}"); fi
  case "$name" in
    "Rocky Linux 8"*|"Rocky Linux 10"*|"Ubuntu 24.04"*) ok "$name" ;;
    *) warn "$name: not one of the systems the installer is made for (Rocky Linux 8 or 10, Ubuntu 24.04); continuing" ;;
  esac
}

check_tools() {
  local t
  for t in git openssl curl; do
    command -v "$t" >/dev/null 2>&1 || pf_fail "$t is not installed"
  done
}

# How to run docker here: directly, or through sudo (asking for the password
# only when there is a terminal). Status 1 when neither works.
pick_docker() {
  if docker info >/dev/null 2>&1; then DOCKER="docker"; return 0; fi
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 || return 1
  if sudo -n docker info >/dev/null 2>&1 || { [ -t 0 ] && sudo docker info >/dev/null 2>&1; }; then
    DOCKER="sudo docker"; return 0
  fi
  return 1
}

check_docker() {
  if ! command -v docker >/dev/null 2>&1; then
    pf_fail "Docker is not installed (deploy/DEPLOYMENT.md, Step 1)"
    return
  fi
  if ! pick_docker; then
    pf_fail "cannot run docker as $(id -un): start Docker, or add the user to the docker group"
    return
  fi
  local server cv
  server=$($DOCKER version --format '{{.Server.Version}}' 2>/dev/null || echo unknown)
  cv=$($DOCKER compose version --short 2>/dev/null || true)
  cv=${cv#v}
  if [ -z "$cv" ]; then pf_fail "the Docker Compose plugin is not installed"; return; fi
  if ! ver_ge "$cv" 2.24; then pf_fail "Docker Compose $cv is too old: 2.24 or later is needed"; return; fi
  ok "Docker $server, Compose $cv$([ "$DOCKER" = docker ] || echo " (through sudo)")"
}

stack_running() { [ -n "$(compose ps -q nginx 2>/dev/null)" ]; }

# Who listens on an address, when ss can say (as root, or through sudo that
# needs no password): its systemd service, else its program and pid.
port_owner() {  # address:port as ss prints it
  local line pid name unit
  line=$(as_root_quiet ss -ltnpH 2>/dev/null | awk -v a="$1" '$4 == a {print; exit}')
  pid=$(printf '%s' "$line" | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p')
  name=$(printf '%s' "$line" | sed -n 's/.*users:(("\([^"]*\)".*/\1/p')
  [ -n "$pid" ] || return 0
  [ "$name" != docker-proxy ] || { printf 'a Docker container'; return; }
  unit=$(ps -o unit= -p "$pid" 2>/dev/null | tr -d ' ' || true)
  case "$unit" in *.service) printf '%s' "$unit" ;; *) printf '%s, pid %s' "${name:-unknown}" "$pid" ;; esac
}

check_ports() {
  if stack_running; then ok "ports 80 and 443 are served by this stack"; return; fi
  if ! command -v ss >/dev/null 2>&1; then warn "cannot check ports 80 and 443 (no ss command)"; return; fi
  local busy addr owner list=''
  busy=$(ss -ltnH 2>/dev/null | awk '{print $4}' | grep -E '[:.](80|443)$' || true)
  if [ -z "$busy" ]; then ok "ports 80 and 443 are free"; return; fi
  while IFS= read -r addr; do
    owner=$(port_owner "$addr")
    list="$list $addr${owner:+ ($owner)}"
  done <<<"$busy"
  pf_fail "ports 80 or 443 are in use:$list"
}

# A published address only this host can reach. (Docker's daemon.json "ip"
# setting does not predict it: on Docker 29 it covers only the default bridge
# network, and Compose stacks still published on 0.0.0.0. So verify() reads
# the address nginx actually got.)
is_loopback() { case "$1" in 127.*|::1|"[::1]"*|localhost) return 0 ;; *) return 1 ;; esac; }

free_gb() {  # directory (or its nearest existing parent)
  local d=$1
  while [ ! -d "$d" ]; do d=$(dirname "$d"); done
  df -Pk "$d" | awk 'NR==2 {printf "%d", $4/1048576}'
}

check_disk() {
  local root gb
  root=$($DOCKER info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
  gb=$(free_gb "$root")
  if [ "$gb" -lt 10 ]; then pf_fail "only $gb GB free for Docker images in $root (10 GB needed)"
  else ok "$gb GB free for images in $root"; fi
}

check_data_space() {  # data directory
  local gb
  gb=$(free_gb "$1")
  if [ "$gb" -lt 20 ]; then warn "only $gb GB free for data under $1; the databases grow with use"
  else ok "$gb GB free for data under $1"; fi
}

check_memory() {
  [ -r /proc/meminfo ] || return 0
  local mb
  mb=$(awk '/^MemTotal:/ {printf "%d", $2/1024}' /proc/meminfo)
  if [ "$mb" -lt 4000 ]; then warn "$mb MB of memory; 4 GB or more is recommended"; else ok "$((mb / 1024)) GB of memory"; fi
}

check_dns() {  # host
  is_ip "$1" && return 0
  if getent hosts "$1" >/dev/null 2>&1; then ok "$1 resolves"
  else warn "$1 does not resolve yet (continuing; browsers will need it)"; fi
}

# Ports Docker publishes go around firewalld and ufw (on a Rocky Linux 10
# host, nginx answered on port 80 from outside with only 443 open in the
# zone). So the host firewall neither has to be opened for MindRouter nor
# keeps anyone from it: these lines say so instead of asking for rules.
check_firewall() {
  local around="Docker publishes 80 and 443 around it, so other machines reach them either way"
  if command -v firewall-cmd >/dev/null 2>&1 && firewall-cmd --state >/dev/null 2>&1; then
    # The zone of the interface that carries the default route, which is not
    # always the default zone.
    local iface zone='' open
    iface=$(route_field dev)
    [ -z "$iface" ] || zone=$(firewall-cmd --get-zone-of-interface="$iface" 2>/dev/null || true)
    [ -n "$zone" ] || zone=$(firewall-cmd --get-default-zone 2>/dev/null || echo public)
    open=$(firewall-cmd --zone="$zone" --list-services 2>/dev/null; firewall-cmd --zone="$zone" --list-ports 2>/dev/null)
    if printf ' %s ' "$open" | tr '\n' ' ' | has_line -E ' (https|443/tcp) '; then ok "firewalld allows HTTPS (zone $zone)"
    else ok "firewalld zone $zone does not list HTTPS, but $around"; fi
  elif command -v ufw >/dev/null 2>&1 && as_root_quiet ufw status 2>/dev/null | has_line 'Status: active'; then
    if as_root_quiet ufw status 2>/dev/null | has_line -E '^(443|443/tcp|Nginx Full|Nginx HTTPS)'; then ok "ufw allows HTTPS"
    else ok "ufw does not list HTTPS, but $around"; fi
  fi
}

check_selinux() {
  command -v getenforce >/dev/null 2>&1 || return 0
  [ "$(getenforce 2>/dev/null)" = "Enforcing" ] || return 0
  if $DOCKER info --format '{{.SecurityOptions}}' 2>/dev/null | has_line selinux; then
    warn "SELinux is enforcing and Docker labels containers: label the data directory and this checkout first: sudo chcon -Rt container_file_t <data directory> $REPO_DIR"
  else
    ok "SELinux enforcing; Docker does not label containers, so nothing to do"
  fi
}

check_network() {
  local url failed=
  for url in https://registry-1.docker.io/v2/ https://pypi.org/simple/ http://archive.ubuntu.com/ubuntu/; do
    curl -s -o /dev/null --max-time 10 "$url" || failed="$failed ${url#*//}"
  done
  if [ -n "$failed" ]; then warn "cannot reach${failed%/}: the image build downloads from there"
  else ok "the build's download sites are reachable"; fi
  say "      (browsers load the dashboard's scripts and styles from cdn.jsdelivr.net)"
}

check_checkout() {  # strict: 1 to refuse local changes
  local changes
  changes=$(git -C "$REPO_DIR" status --porcelain --untracked-files=no 2>/dev/null || true)
  if [ -z "$changes" ]; then ok "the checkout has no local changes"; return; fi
  if [ "$1" -eq 1 ]; then
    bad "files in this checkout were changed locally:"
    printf '%s\n' "$changes" | sed 's/^/        /' >&3
    die "$EXIT_REFUSED" "an upgrade would overwrite them; commit, stash or undo them first"
  fi
  warn "files in this checkout were changed locally; an upgrade will stop until they are committed or undone"
}

# The checks without which nothing else can run: done first, before any
# question is asked.
BASICS_DONE=0
preflight_basics() {
  [ "$BASICS_DONE" -eq 0 ] || return 0
  say ""
  say "Checking this host..."
  check_os
  check_tools
  check_docker
  [ "$PREFLIGHT_FAILED" -eq 0 ] || die "$EXIT_PREFLIGHT" "fix the problems above and run the installer again"
  BASICS_DONE=1
}

preflight() {  # data-dir host strict-checkout (data-dir and host blank: not known yet)
  preflight_basics
  say ""
  say "Checking ports, disk and network..."
  check_ports
  check_disk
  [ -z "$1" ] || check_data_space "$1"
  check_memory
  [ -z "$2" ] || check_dns "$2"
  check_firewall
  check_selinux
  check_network
  check_checkout "$3"
  [ "$PREFLIGHT_FAILED" -eq 0 ] || die "$EXIT_PREFLIGHT" "fix the problems above and run the installer again"
}

# --- detecting an existing install --------------------------------------------------

EXISTING_PROJECT=
EXISTING_WHY=
EXISTING_FILES=

# Signs of an install made without this installer: settings files, this
# checkout's containers, or the database volume Compose would use here.
detect_existing() {
  local p v
  EXISTING_WHY=
  EXISTING_FILES=
  if [ -f "$LEGACY_ENV_FILE" ]; then EXISTING_WHY="$EXISTING_WHY .env.prod;"; fi
  if [ -f "$ENV_FILE" ] && v=$(env_get "$ENV_FILE" REDIS_PASSWORD) && [ -n "$v" ] && [ "${v#CHANGE_THIS}" = "$v" ]; then
    # The installer's own, without a database, is from a first install that stopped.
    v=$(env_value MARIADB_HOST_PATH)
    if [ -z "$v" ] || ! no_files "$v" || ! head -n 1 "$ENV_FILE" | has_line '^# Written by install.sh'; then
      EXISTING_WHY="$EXISTING_WHY .env with settings;"
    fi
  fi
  p=$(env_value COMPOSE_PROJECT_NAME)
  if [ -z "$p" ]; then
    p=$($DOCKER ps -a --filter "label=com.docker.compose.project.working_dir=$REPO_DIR" \
      --format '{{.Label "com.docker.compose.project"}}' 2>/dev/null | head -n 1 || true)
  fi
  [ -n "$p" ] || p=$(default_project)
  EXISTING_PROJECT=$p
  if $DOCKER volume ls -q 2>/dev/null | has_line -x "${p}_mariadb_data"; then EXISTING_WHY="$EXISTING_WHY database volume ${p}_mariadb_data;"; fi
  EXISTING_FILES=$($DOCKER ps -a --filter "label=com.docker.compose.project=$p" \
    --format '{{.Label "com.docker.compose.project.config_files"}}' 2>/dev/null | sort -u | tr '\n' ' ' || true)
  [ -z "$EXISTING_FILES" ] || EXISTING_WHY="$EXISTING_WHY containers of project $p;"
  [ -n "$EXISTING_WHY" ]
}

default_project() { lower "$(basename "$REPO_DIR")" | tr -cd 'a-z0-9_-'; }

# --- writing .env -----------------------------------------------------------------

HOST=
DATA_DIR=
CERT_KIND=
LIBREOFFICE=true
PROJECT=
ADOPTED=no

derive() {  # rule -> value
  case "$1" in
    url) printf 'https://%s' "$HOST" ;;
    cors) printf '["https://%s"]' "$HOST" ;;
    azure_redirect) printf 'https://%s/login/azure/authorized' "$HOST" ;;
    db_url) printf 'mysql+pymysql://%s:%s@mariadb:3306/%s' "$(getv MRV MYSQL_USER)" "$(getv MRV MYSQL_PASSWORD)" "$(getv MRV MYSQL_DATABASE)" ;;
    archive_db_url) printf 'mysql+pymysql://%s:%s@mariadb-archive:3307/%s' "$(getv MRV MYSQL_USER)" "$(getv MRV MYSQL_PASSWORD)" "$(getv MRV MYSQL_DATABASE)" ;;
    path:*) printf '%s/%s' "$DATA_DIR" "${1#path:}" ;;
    *) die "$EXIT_FAILED" "unknown rule $1 in the settings table" ;;
  esac
}

# Fills MRV_<KEY> for every key the installer writes. Existing values
# (MRO_<KEY>) win, except for fixed keys; on adopt, paths come from the mounts.
resolve_settings() {
  local key class rule ex
  while read -r key class rule; do
    case "$key" in ''|\#*) continue ;; esac
    if [ "$class" != fixed ] && hasv MRO "$key"; then setv MRV "$key" "$(getv MRO "$key")"; continue; fi
    case "$class" in
      fixed) setv MRV "$key" "$rule" ;;
      project) setv MRV "$key" "$PROJECT" ;;
      asked) setv MRV "$key" "$LIBREOFFICE" ;;
      generated) setv MRV "$key" "$(gen_secret)" ;;
      default)
        # Only MYSQL_USER and MYSQL_DATABASE are needed (for the URLs); others
        # keep the example line as it is.
        case "$key" in MYSQL_USER|MYSQL_DATABASE)
          ex=$(env_get "$EXAMPLE_FILE" "$key" || echo mindrouter); setv MRV "$key" "$ex" ;;
        esac ;;
    esac
  done <<EOF
$(settings_table)
EOF
  while read -r key class rule; do
    case "$key" in ''|\#*) continue ;; esac
    [ "$class" = derived ] || continue
    hasv MRV "$key" && continue
    if [ "$ADOPTED" = yes ] && [ "${rule#path:}" != "$rule" ]; then continue; fi  # adopt: paths from the mounts
    setv MRV "$key" "$(derive "$rule")"
  done <<EOF
$(settings_table)
EOF
}

# Writes .env from .env.prod.example: the example's comments and order, with
# the resolved values; keys an existing install set that the example does not
# have are kept at the end.
write_env() {
  local tmp line key written=" " extra=
  tmp="$ENV_FILE.tmp"
  (umask 077 && rm -f "$tmp" && : >"$tmp")
  {
    echo "# Written by install.sh $(repo_version) on $(date -u '+%Y-%m-%d'). Settings for"
    echo "# docker-compose.prod.yml; see .env.prod.example for what each one does."
    echo "# Keep this file private and backed up: it holds the database passwords."
    echo
    while IFS= read -r line || [ -n "$line" ]; do
      if [[ $line =~ ^#?([A-Z][A-Z0-9_]*)=(.*)$ ]]; then
        key=${BASH_REMATCH[1]}
        case "$written" in *" $key "*) continue ;; esac
        if hasv MRV "$key"; then
          printf '%s=%s\n' "$key" "$(getv MRV "$key")"
          written="$written$key "
          continue
        fi
      fi
      printf '%s\n' "$line"
    done <"$EXAMPLE_FILE"
    if hasv MRV COMPOSE_PROJECT_NAME && [ "${written#* COMPOSE_PROJECT_NAME }" = "$written" ]; then
      printf '\n# The Compose project name, which names the containers and volumes.\n'
      printf 'COMPOSE_PROJECT_NAME=%s\n' "$(getv MRV COMPOSE_PROJECT_NAME)"
      written="${written}COMPOSE_PROJECT_NAME "
    fi
    for key in $OLD_KEYS; do
      case "$written" in *" $key "*) continue ;; esac
      [ -n "$extra" ] || { printf '\n# Kept from the previous configuration (not in .env.prod.example)\n'; extra=1; }
      printf '%s=%s\n' "$key" "$(getv MRO "$key")"
    done
  } >"$tmp"
  mv -f "$tmp" "$ENV_FILE"
}

# Reads the existing settings into MRO_<KEY>. Container settings come from
# .env.prod and then .env (.env wins, as in the stack); the values Compose
# interpolates come from .env only, since Compose never read them from
# .env.prod (copying those would point the stack at other directories).
OLD_KEYS=
# shellcheck disable=SC2094  # only reads
load_existing() {
  local file line key value cvars
  cvars=" $(compose_vars | tr '\n' ' ') "
  OLD_KEYS=
  for file in "$LEGACY_ENV_FILE" "$ENV_FILE"; do
    [ -f "$file" ] || continue
    while IFS= read -r line || [ -n "$line" ]; do
      [[ $line =~ ^([A-Z][A-Z0-9_]*)=(.*)$ ]] || continue
      key=${BASH_REMATCH[1]} value=${BASH_REMATCH[2]}
      if [ "$file" = "$LEGACY_ENV_FILE" ]; then
        case "$cvars" in *" $key "*) continue ;; esac
      fi
      hasv MRO "$key" || OLD_KEYS="$OLD_KEYS $key"
      setv MRO "$key" "$value"
    done <"$file"
  done
}

# Adds keys a new release introduced to an existing .env (upgrade).
add_new_settings() {
  local key class rule added=
  OLD_KEYS=
  load_existing
  while read -r key class rule; do
    case "$key" in ''|\#*) continue ;; esac
    hasv MRO "$key" && continue
    case "$class" in
      generated) env_set "$ENV_FILE" "$key" "$(gen_secret)"; added="$added $key" ;;
      fixed) env_set "$ENV_FILE" "$key" "$rule"; added="$added $key" ;;
      derived)
        case "$rule" in path:*|db_url|archive_db_url) continue ;; esac  # never move data or change credentials
        env_set "$ENV_FILE" "$key" "$(derive "$rule")"; added="$added $key" ;;
      *) : ;;  # defaults apply without a line in .env
    esac
  done <<EOF
$(settings_table)
EOF
  [ -z "$added" ] || ok "new settings added to .env:$added"
}

# --- certificate --------------------------------------------------------------------

CERT=          # the new certificate and key; blank: self-signed
KEY=
KEEP_CERT=1    # 1: the pair in nginx/ssl stays
CERT_FILE="$SSL_DIR/fullchain.crt"
CERT_KEY="$SSL_DIR/server.key"

same_key() {  # certificate key: do they belong together?
  local a b
  a=$(openssl x509 -in "$1" -noout -pubkey 2>/dev/null) \
    && b=$(openssl pkey -passin pass: -in "$2" -pubout </dev/null 2>/dev/null) && [ "$a" = "$b" ]
}

cert_kind() {  # file -> self-signed or provided
  local issuer subject
  issuer=$(openssl x509 -in "$1" -noout -issuer 2>/dev/null | sed 's/^issuer=//')
  subject=$(openssl x509 -in "$1" -noout -subject 2>/dev/null | sed 's/^subject=//')
  if [ -n "$issuer" ] && [ "$issuer" = "$subject" ]; then echo self-signed; else echo provided; fi
}

cert_faults() {  # file -> what browsers will not like about it, a line each
  local check=-checkhost
  ! is_ip "$HOST" || check=-checkip
  openssl x509 -in "$1" -noout -checkend 2592000 >/dev/null 2>&1 || echo "the certificate expires within 30 days"
  case "$(openssl x509 -in "$1" -noout "$check" "$HOST" 2>/dev/null)" in
    *"NOT match"*) echo "the certificate does not name $HOST; browsers will reject it" ;;
  esac
}

# Can the pair in nginx/ssl stay? One that the installer made only while it
# names the host and is valid. (A key only root can read is not compared.)
cert_can_stay() {
  if [ -z "$CERT_KIND" ]; then   # a first install, and nothing known yet
    [ -s "$CERT_FILE" ] && [ -s "$CERT_KEY" ] || return 1
    [ ! -r "$CERT_KEY" ] || same_key "$CERT_FILE" "$CERT_KEY" || return 1
    CERT_KIND=$(cert_kind "$CERT_FILE")
  fi
  [ "$CERT_KIND" = provided ] || [ -z "$(cert_faults "$CERT_FILE")" ]
}

review_certificate() {  # the chosen certificate against HOST, which may be new
  local file=$CERT line
  if [ "$KEEP_CERT" -eq 1 ]; then
    if cert_can_stay; then file=$CERT_FILE; else KEEP_CERT=0; fi
  fi
  [ -n "$file" ] || return 0
  while IFS= read -r line; do [ -z "$line" ] || warn "$line"; done <<<"$(cert_faults "$file")"
}

# Installs CERT and KEY, or a self-signed pair. Both new files are complete
# before the old ones move to SAVED.
install_certificate() {
  mkdir -p "$SSL_DIR"
  if [ -z "$CERT" ]; then
    local san="DNS:$HOST"
    ! is_ip "$HOST" || san="IP:$HOST"
    run_step "Creating a self-signed certificate for $HOST" \
      openssl req -x509 -newkey rsa:2048 -sha256 -days 825 -nodes \
        -keyout "$CERT_KEY.tmp" -out "$CERT_FILE.tmp" -subj "/CN=$HOST" -addext "subjectAltName=$san"
    CERT_KIND=self-signed
  else
    cp "$CERT" "$CERT_FILE.tmp"
    (umask 077 && cp "$KEY" "$CERT_KEY.tmp")
    CERT_KIND=provided
  fi
  chmod 600 "$CERT_KEY.tmp"
  if [ -e "$CERT_FILE" ] || [ -e "$CERT_KEY" ]; then
    [ -n "$SAVED" ] || new_config_backup install
    [ ! -e "$CERT_FILE" ] || mv "$CERT_FILE" "$SAVED/"
    [ ! -e "$CERT_KEY" ] || mv "$CERT_KEY" "$SAVED/"
    ok "the certificate that was in nginx/ssl is now in $SAVED"
  fi
  mv "$CERT_FILE.tmp" "$CERT_FILE"
  mv "$CERT_KEY.tmp" "$CERT_KEY"
  ok "certificate installed"
}

# --- running the stack ----------------------------------------------------------------

health() {  # service -> healthy, starting, running, exited, missing...
  local cid
  cid=$(compose ps -a -q "$1" 2>/dev/null | head -n 1)
  [ -n "$cid" ] || { echo missing; return; }
  $DOCKER inspect --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' "$cid" 2>/dev/null || echo missing
}

wait_healthy() {  # service...
  local svc start state
  for svc in "$@"; do
    printf 'Waiting for %s... ' "$svc" >&3
    start=$(date +%s)
    while :; do
      state=$(health "$svc")
      [ "$state" = healthy ] && { say "healthy"; break; }
      if [ "$state" = exited ] || [ "$state" = unhealthy ] || [ $(($(date +%s) - start)) -ge "$WAIT_SECONDS" ]; then
        say "$state"
        compose logs --tail 30 "$svc" 2>&1 | sed 's/^/    /' >&2 || true
        die "$EXIT_FAILED" "$svc did not become healthy"
      fi
      sleep 3
    done
  done
}

image_of_running() {  # service -> image of its container, if any
  local cid
  cid=$(compose ps -a -q "$1" 2>/dev/null | head -n 1)
  [ -n "$cid" ] || return 1
  $DOCKER inspect --format '{{.Config.Image}}' "$cid" 2>/dev/null
}

# Starts the databases and Redis. When the MariaDB version changes, stops the
# app first and gives MariaDB time for a clean shutdown (the image then
# upgrades its system tables on start; deploy/DEPLOYMENT.md, "Upgrading MariaDB").
start_databases() {
  local svc old new changing=
  for svc in mariadb mariadb-archive; do
    old=$(image_of_running "$svc" || true)
    new=$(compose config --images "$svc" 2>/dev/null | head -n 1)
    if [ -n "$old" ] && [ -n "$new" ] && [ "$old" != "$new" ]; then changing="$old -> $new"; fi
  done
  if [ -n "$changing" ]; then
    say "MariaDB changes version ($changing): the app stops while both databases restart."
    run_step "Stopping the app" compose stop app nginx
    run_step "Stopping the databases cleanly" compose stop -t 300 mariadb mariadb-archive
  fi
  run_step "Preparing the data directories" compose run --rm --no-deps storage-init
  run_step "Starting the databases and Redis" compose up -d mariadb mariadb-archive redis
  wait_healthy mariadb mariadb-archive redis
  if [ -n "$changing" ]; then
    for svc in mariadb mariadb-archive; do
      if compose logs --no-log-prefix "$svc" 2>/dev/null | has_line 'Finished mariadb-upgrade'; then ok "$svc upgraded"
      else warn "$svc: no \"Finished mariadb-upgrade\" in its log; check: docker compose logs $svc"; fi
    done
  fi
}

migrate() {
  run_step "Migrating the database" compose run --rm --no-deps -T app alembic upgrade head
  run_step "Checking the schema" compose run --rm --no-deps -T app python -m backend.app.bootstrap schema
}

# Compose's own progress lines ("Network x Creating", "Container y Created").
compose_noise() {
  grep -vE '^[[:space:]]*(Network|Volume|Container) [^[:space:]]+ +(Creating|Created|Starting|Started|Recreate|Recreated|Running|Waiting|Healthy)[[:space:]]*$' || true
}

check_config() {  # [what to say when it fails]
  printf 'Checking the configuration... ' >&3
  local out
  # The check names settings but never prints their values.
  if out=$(compose run --rm --no-deps -T app python -m backend.app.bootstrap check 2>&1 | compose_noise; exit "${PIPESTATUS[0]}"); then
    say "ok"
    log "configuration check: ok"
    [ -z "$out" ] || printf '%s\n' "$out" | sed 's/^/      /' >&3
    return 0
  fi
  say "problems found"
  printf '%s\n' "$out" | sed 's/^/    /' >&2
  die "$EXIT_FAILED" "${1:-fix the settings above in .env, then run the installer again}"
}

build_app() {  # [options for compose build]
  run_step "Building the app image (LibreOffice: $LIBREOFFICE; the first build takes a while; progress in .install.log)" compose build "$@" app
}

keep_image() {  # tag: a second name for the present image, to go back to
  $DOCKER image inspect "$PROJECT-app" >/dev/null 2>&1 || return 0
  # shellcheck disable=SC2086  # $DOCKER may be "sudo docker"
  run_step "Keeping the current image as $PROJECT-app:$1" $DOCKER image tag "$PROJECT-app" "$PROJECT-app:$1"
}

pull_images() {
  run_step "Pulling the database, Redis and nginx images" compose pull --quiet mariadb mariadb-archive redis nginx storage-init
}

start_all() {
  run_step "Starting MindRouter" compose up -d
  wait_healthy app
}

ADMIN_PASSWORD=
ADMIN_PASSWORD_GENERATED=0
create_admin() {
  local key err
  # Shown now as well as at the end, so a later failure cannot lose it.
  if [ "$ADMIN_PASSWORD_GENERATED" -eq 1 ]; then
    if [ "$JSON" -eq 1 ]; then ADMIN_UNSHOWN=1
    else say "  Admin login admin, password $ADMIN_PASSWORD (shown once more at the end; store it)"; fi
  fi
  printf 'Creating the first admin... ' >&3
  local code=0
  err=$(mktemp)
  # The password goes in on stdin and the key comes out on stdout: neither
  # appears on a command line or in a file inside the container.
  key=$(printf '%s\n' "$ADMIN_PASSWORD" | compose run --rm --no-deps -T app \
    python -m backend.app.bootstrap admin --username admin --email "${ADMIN_EMAIL:-$DEFAULT_ADMIN_EMAIL}" 2>"$err") || code=$?
  if [ "$code" -eq 0 ] && [ -n "$key" ]; then
    (umask 077 && printf '%s\n' "$key" >"$KEY_FILE")
    chmod 600 "$KEY_FILE"
    rm -f "$err"
    say "done"
    return 0
  fi
  say "failed"
  sed 's/^/    /' "$err" >&2
  rm -f "$err"
  if [ "$code" -eq 3 ]; then warn "an earlier run created admin already. The password of that run counts; the one of this run was not used. If nobody has it: docs/installer.md, \"Secrets\""; ADMIN_PASSWORD=; ADMIN_UNSHOWN=0; return 0; fi
  ADMIN_UNSHOWN=0
  die "$EXIT_FAILED" "the first admin was not created"
}

# Saves who decides about groups, and RULES, in the database. Status 1: not
# saved, WHY says why. Other rules that are there already stay.
save_groups() {
  local rule out args code=0
  args=(--decided-by "$DECIDES")
  for rule in $RULES; do args+=(--rule "$rule"); done
  printf 'Saving who decides about groups... ' >&3
  out=$(compose run --rm --no-deps -T app python -m backend.app.bootstrap groups "${args[@]}" 2>&1 </dev/null) || code=$?
  log "groups ${args[*]}: $out"
  WHY=$(printf '%s\n' "$out" | sed -n 's/^Not saved: //p')
  WHY=${WHY:-see $LOG_FILE_PATH}
  case "$code" in
    0) say "done" ;;
    # Other rules are there. An install that carries on leaves them; otherwise
    # a change that was asked for was not made.
    3) say "not changed"; if [ -n "$RESUME" ]; then warn "$WHY"; else vfail "$WHY"; fi ;;
    *) say "failed"; return 1 ;;
  esac
}

# What a running install has, from its database: NOW_... and GROUP_LIST.
NOW_DECIDES='' NOW_TRIAL=no NOW_PEOPLE=0
read_groups() {
  local out line
  out=$(compose exec -T app python -m backend.app.bootstrap groups 2>>"$LOG_FILE_PATH" </dev/null) || return 1
  GROUP_LIST=
  while IFS= read -r line; do
    case "$line" in
      decided_by=*) NOW_DECIDES=${line#*=} ;;
      trial=*) NOW_TRIAL=${line#*=} ;;
      rules=*) NOW_RULES=${line#*=} ;;
      entra_people=*) NOW_PEOPLE=${line#*=} ;;
      group=*) GROUP_LIST="$GROUP_LIST${GROUP_LIST:+$'\n'}${line#group=}" ;;
    esac
  done <<<"$out"
  [ -n "$NOW_DECIDES" ]
}

now_groups() {  # after read_groups, in words
  local trial=
  [ "$NOW_TRIAL" != yes ] || trial=", on trial"
  printf '%s' "$(decides_title "$NOW_DECIDES")"
  [ "$NOW_RULES" -eq 0 ] || printf ' (%s %s%s)' "$NOW_RULES" "$([ "$NOW_RULES" -eq 1 ] && echo rule || echo rules)" "$trial"
}

# --- verification -------------------------------------------------------------------

VERIFY_FAILED=0
vfail() { bad "$*"; VERIFY_FAILED=1; }

# GET through nginx on this host, by the public name (DNS not needed), with
# extra curl options (such as a header) read from stdin so that secrets stay
# off the command line. Prints the HTTP status (000: no answer), or what curl
# can say instead.
https_get() {  # path [what]
  local args what='%{http_code}'
  args=(-s -o /dev/null -w "${2:-$what}" --max-time 15)
  is_ip "$HOST" || args+=(--resolve "$HOST:443:127.0.0.1")
  if [ "$CERT_KIND" = self-signed ]; then
    args+=(--cacert "$SSL_DIR/fullchain.crt")
  elif ! curl "${args[@]}" "https://$HOST/healthz" >/dev/null 2>&1; then
    args+=(-k)  # a certificate this host does not trust; verify() warns about it
  fi
  curl "${args[@]}" --config - "https://$HOST$1" || true
}

https_answers() { [ "$(https_get /healthz </dev/null)" = 200 ]; }

running_version() {
  compose exec -T app python -c 'from backend.app.settings import get_settings; print(get_settings().app_version)' 2>/dev/null </dev/null \
    | tr -d '\r' | tail -n 1 || true
}

# Does MindRouter's sign-in page lead to the provider? Microsoft and Google are
# then asked once whether they know our address. With prompt=none Microsoft
# sends us back to an address it knows, and otherwise stays on its own page with
# error 50058. Any other answer says nothing: their pages are not made for this.
ADDRESS_KNOWN=0
check_sign_in() {  # provider
  local name path=$1 to address said
  name=$(provider_name "$1")
  [ "$1" != entra ] || path=azure
  to=$(https_get "/login/$path" '%{redirect_url}' </dev/null)
  case "$to" in
    ''|"https://$HOST/"*)
      said=$(printf '%s' "$to" | sed -n 's/.*[?]error=\([^&]*\).*/: \1/p' | tr '+' ' ')
      vfail "https://$HOST/login/$path does not lead to $name$said"
      return ;;
  esac
  ok "https://$HOST/login/$path leads to $name"
  case "$1" in entra|google) ;; *) return 0 ;; esac
  address=$(redirect_address "$1")
  said=$(curl -s --max-time 15 -w '\n%{redirect_url}' "$to&prompt=none" 2>/dev/null) || return 0
  case "$said" in
    *$'\n'"$address"*) ok "$name knows the address $address"; ADDRESS_KNOWN=1 ;;
    # Google writes the name of the error in Base64.
    *AADSTS50058*|*AADSTS50011*|*ZWRpcmVjdF91cmlfbWlzbWF0Y2*)
      warn "$name does not seem to know this address yet. Add it there, exactly: $address" ;;
    *Cg5pbnZhbGlkX2NsaWVud*) warn "Google does not know this client ID" ;;
  esac
}

verify() {
  local code version expected
  say ""
  say "Checking the install..."
  code=$(https_get /healthz </dev/null)
  if [ "$code" = 200 ]; then ok "https://$HOST answers"; else vfail "https://$HOST/healthz answered ${code:-nothing} (expected 200)"; fi
  local bound
  bound=$(compose port nginx 443 2>/dev/null | head -n 1 || true)
  if [ -n "$bound" ] && is_loopback "$bound"; then
    warn "nginx is published on $bound only, so only this host reaches it, not other machines (docs/installer.md, When something fails)"
  fi
  if [ "$CERT_KIND" != self-signed ] && ! curl -s -o /dev/null --max-time 15 --resolve "$HOST:443:127.0.0.1" "https://$HOST/healthz"; then
    warn "this host does not trust the certificate (a private CA?); browsers may not either"
  fi
  if [ -s "$KEY_FILE" ]; then
    code=$(printf 'header = "Authorization: Bearer %s"\n' "$(cat "$KEY_FILE")" | https_get /api/admin/nodes)
    if [ "$code" = 200 ]; then ok "the admin API key works"; else vfail "the admin API key was refused (${code:-no answer})"; fi
  fi
  expected=$(repo_version)
  version=$(running_version)
  if [ "$version" = "$expected" ]; then ok "the app runs version $version"; else vfail "the app reports version ${version:-unknown}, not $expected"; fi
  local ready
  ready=$(compose exec -T app curl -s http://localhost:8000/readyz 2>/dev/null || true)
  case "$ready" in *'"database":true'*'"schema":true'*|*'"schema":true'*'"database":true'*) ok "database connected, schema current" ;;
    *) vfail "readiness: ${ready:-no answer}" ;; esac
  if compose logs --no-log-prefix app 2>/dev/null | has_line archive_db_init_failed; then vfail "the archive database did not connect (docker compose logs app | grep archive_db)"
  elif compose logs --no-log-prefix app 2>/dev/null | has_line archive_db_initialized; then ok "the archive database is connected"
  else warn "no archive_db_initialized in the app's log yet"; fi
}

# --- summary --------------------------------------------------------------------------

json_str() { printf '"%s"' "$(printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g')"; }

json_sign_in() {  # the fields for it, when a provider is on
  local provider list=
  for provider in $(providers_on); do list="$list${list:+, }$(json_str "$provider")"; done
  [ -n "$list" ] || return 0
  printf ', "sso": [%s]' "$list"
  case "$list" in *entra*) ! read_groups || printf ', "groups": %s' "$(json_str "$NOW_DECIDES")" ;; esac
}

cert_end() {  # file -> the day it ends, such as 1 January 2028
  openssl x509 -in "$1" -noout -enddate 2>/dev/null | sed 's/^notAfter=//' | awk '{
    split("January February March April May June July August September October November December", months, " ")
    for (m in months) if (index(months[m], $1) == 1) print $2, months[m], $4}'
}

summary() {  # mode
  local version on cert
  version=$(repo_version)
  if [ "$JSON" -eq 1 ]; then
    {
      printf '{"status": %s, "mode": %s, "version": %s, "url": %s' \
        "$(json_str "$([ "$VERIFY_FAILED" -eq 0 ] && echo ok || echo verify_failed)")" "$(json_str "$1")" \
        "$(json_str "$version")" "$(json_str "https://$HOST")"
      printf ', "certificate": %s, "libreoffice": %s, "data_dir": %s' "$(json_str "$CERT_KIND")" \
        "$([ "$LIBREOFFICE" = true ] && echo true || echo false)" "$(json_str "$DATA_DIR")"
      json_sign_in
      [ ! -s "$KEY_FILE" ] || printf ', "admin_api_key_file": %s' "$(json_str "$KEY_FILE")"
      [ "$1" != install ] || printf ', "admin_username": "admin"'
      [ "$ADMIN_PASSWORD_GENERATED" -ne 1 ] || [ -z "$ADMIN_PASSWORD" ] || printf ', "admin_password": %s' "$(json_str "$ADMIN_PASSWORD")"
      [ -z "$BACKUP_DIR" ] || printf ', "backup_dir": %s' "$(json_str "$BACKUP_DIR")"
      printf '}\n'
    }
    ADMIN_UNSHOWN=0
    return
  fi
  on=$(provider_names)
  say ""
  if [ "$1" = sso ]; then
    [ -z "$SSO" ] || say "Sign-in with $(provider_name "$SSO") is on."
    [ "${SSO:-entra}" != entra ] || ! read_groups || say "Groups: $(now_groups)."
    what_next sso
    return
  fi
  say "MindRouter $version is running at https://$HOST"
  if [ "$1" = install ] && [ -n "$ADMIN_PASSWORD" ]; then
    say "  Administrator:  admin"
    if [ "$ADMIN_PASSWORD_GENERATED" -eq 1 ]; then say "  Password:       $ADMIN_PASSWORD   (not shown again; store it now)"
    else say "  Password:       the one you entered"; fi
  elif [ "$1" = install ]; then
    say "  Administrator:  admin, with the password of the earlier run that created it"
  fi
  if [ -n "$on" ]; then say "  Sign-in:        $on; \"admin\" under \"Sign in with a local account\""
  else say "  Sign-in:        local accounts only"; fi
  case "$on" in *Entra*) ! read_groups || say "  Groups:         $(now_groups)" ;; esac
  cert=$(cert_end "$CERT_FILE")
  cert=${cert:+valid until $cert}
  if [ "$CERT_KIND" = self-signed ]; then
    cert="self-signed, for testing only${cert:+; $cert}"
    [ "$1" = install ] || cert="$cert (replace it: ./install.sh --reconfigure)"
  fi
  say "  Certificate:    ${cert:-$CERT_KIND}"
  say "  Settings:       $ENV_FILE (keep a copy: the passwords are in it)"
  [ ! -s "$KEY_FILE" ] || say "  Admin API key:  $KEY_FILE"
  say "  Data:           $DATA_DIR"
  [ -z "$BACKUP_DIR" ] || say "  Backup:         $BACKUP_DIR"
  [ "$1" != install ] || what_next install
}

STEP=0
next_step() {  # text
  local nl=$'\n'
  [ "$STEP" -gt 0 ] || { say ""; say "What you do next:"; }
  STEP=$((STEP + 1))
  say "$(printf '%3d  %s' "$STEP" "${1//$nl/$nl     }")"
}

what_next() {  # install, or sso: only what this run has opened
  local expected='' address site="https://$HOST"
  if [ "$CERT_KIND" = self-signed ]; then expected=$'\n'"(the browser's warning about the certificate is expected)"; fi
  if [ -z "$SSO" ] && [ "$1" = install ]; then next_step "Sign in as admin: $site/login$expected"; fi
  if [ -n "$SSO" ]; then
    [ "$ADDRESS_KNOWN" -eq 1 ] || [ "$SSO" = saml ] || [ "$NEW_PROVIDER$ENTRA_ADDRESS" = 0 ] \
      || next_step "Make sure that this address is registered at $(provider_name "$SSO"), exactly:"$'\n'"$(redirect_address "$SSO")"
    [ "$SSO" != saml ] || next_step "Your identity provider can now read $site/saml/metadata"
    next_step "Try the sign-in, in a private window: $site/login$expected"
    [ -n "$ADMIN_EMAIL" ] || [ "$NEW_PROVIDER" -eq 0 ] \
      || next_step "To be administrator yourself: after your first sign-in, sign in as admin and give"$'\n'"yourself the group Admin: $site/admin/users"
  fi
  [ -z "$RULES" ] || next_step "After some sign-ins, see whether the rules fit anybody: $site/admin/group-rules"
  [ "$1" = install ] || return 0
  next_step "Add your first model server: $site/admin/backends"
  next_step "Before others sign in, read the user agreement and set the time zone"$'\n'"($site/admin/settings) and your organization's name"$'\n'"($site/admin/branding)"
  if [ -n "$LATER" ]; then
    address=$(redirect_address "$LATER")
    [ "$LATER" != saml ] || address="$address (entity ID $(entity_id))"
    next_step "For sign-in with $(provider_name "$LATER"), register this address there, then start"$'\n'"./install.sh again and choose 2: $address"
  elif [ -z "$SSO" ]; then next_step "For sign-in with your organization's accounts, start ./install.sh again and choose 2"; fi
  [ "$CERT_KIND" != self-signed ] || next_step "Before real use, get a certificate, start ./install.sh again and choose 3"
  next_step 'Back up the databases regularly: deploy/DEPLOYMENT.md, "Backup and Restore"'
}

rollback_note() {  # from-version backup-dir old-commit
  say ""
  local needs=""
  ver_ge "$1" 2.9.139 || needs=2.9.139
  ver_ge "$1" 2.9.138 || needs=2.9.138
  [ -z "$needs" ] || {
    say "Before these commands, follow deploy/DEPLOYMENT.md, \"Upgrading an install from"
    say "before $needs\": going back past that version needs a step first."
  }
  ver_ge "$1" 2.9.146 || {
    say "If a model server asks for its server key, or a sidecar uses it, first follow"
    say "docs/server-keys.md, \"Undo\": $1 sends no server key."
  }
  say "To go back to $1:"
  say "  git checkout $3"
  say "  cp $2/env .env"
  say "  cp $2/install-state .install-state"
  say "  docker image tag $PROJECT-app:$1-rollback $PROJECT-app:latest"
  say "  docker compose up -d"
  say "This restores the previous image and settings only. Releases do not yet say"
  say "whether their migrations work with the previous code; if the old version"
  say "fails against the migrated database, restore $2/mindrouter.sql.gz"
  say "(deploy/DEPLOYMENT.md, \"Backup and Restore\")."
}

# --- backups ----------------------------------------------------------------------------

dump_complete() {  # file: a gzip mariadb-dump that ran to the end
  gzip -t "$1" 2>/dev/null && gzip -dc "$1" | tail -n 1 | has_line '^-- Dump completed'
}

backup_databases() {  # directory
  local svc file
  if [ "$SKIP_BACKUP" -eq 1 ]; then warn "no database backup (--skip-backup)"; return; fi
  if [ -s "$1/mindrouter.sql.gz" ] && [ -s "$1/mindrouter-archive.sql.gz" ] \
      && dump_complete "$1/mindrouter.sql.gz" && dump_complete "$1/mindrouter-archive.sql.gz"; then
    ok "keeping the database backups the earlier attempt took, in $1"
    return
  fi
  for svc in mariadb mariadb-archive; do
    if [ "$(health "$svc")" != healthy ]; then
      local cid
      cid=$(compose ps -a -q "$svc" 2>/dev/null | head -n 1)
      [ -n "$cid" ] || die "$EXIT_REFUSED" "$svc is not running, so it cannot be backed up; start the current stack first (docker compose up -d), or use --skip-backup"
      # shellcheck disable=SC2086  # $DOCKER may be "sudo docker"
      run_step "Starting $svc with its current version, for the backup" $DOCKER start "$cid"
      wait_healthy "$svc"
    fi
  done
  local need have
  # shellcheck disable=SC2016  # expanded inside the container
  need=$(compose exec -T mariadb sh -c 'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" exec mariadb -N -uroot -e "SELECT COALESCE(SUM(data_length+index_length),0) DIV 1073741824 FROM information_schema.TABLES"' 2>/dev/null | tail -n 1 || echo 0)
  have=$(free_gb "$1")
  if [ "${need:-0}" -gt 0 ] && [ "$have" -lt $(( (need + 1) / 2 )) ]; then
    die "$EXIT_REFUSED" "the main database holds about $need GB and only $have GB is free in $1; free space, or use --skip-backup after taking your own backup"
  fi
  for svc in mariadb mariadb-archive; do
    file="$1/mindrouter.sql.gz"
    [ "$svc" = mariadb ] || file="$1/mindrouter-archive.sql.gz"
    printf 'Backing up %s... ' "$svc" >&3
    # shellcheck disable=SC2016  # expanded inside the container
    # The password reaches mariadb-dump through MYSQL_PWD, not its command line.
    if compose exec -T "$svc" sh -c 'MYSQL_PWD="$MYSQL_ROOT_PASSWORD" exec mariadb-dump --single-transaction --quick --routines --events -uroot "$MYSQL_DATABASE"' 2>>"$LOG_FILE_PATH" | gzip >"$file" \
        && dump_complete "$file"; then
      say "done ($(du -h "$file" | cut -f1))"
    else
      say "failed"
      die "$EXIT_FAILED" "the backup of $svc failed, so nothing was changed; see $LOG_FILE_PATH"
    fi
  done
}

ensure_backups_dir() {  # owned by the user running the installer, private
  as_root mkdir -p "$DATA_DIR/backups"
  as_root chown "$(id -u):$(id -g)" "$DATA_DIR/backups"
  chmod 700 "$DATA_DIR/backups"
}

new_backup_dir() {  # label -> path
  local dir
  dir="$DATA_DIR/backups/$(date '+%Y%m%d-%H%M%S')-$1"
  ensure_backups_dir
  mkdir -m 700 "$dir"
  printf '%s' "$dir"
}

SAVED=
new_config_backup() {  # label -> SAVED, a private folder for the files this run replaces
  SAVED="$CONFIG_BACKUPS/$(date '+%Y%m%d-%H%M%S')-$1"
  [ ! -e "$SAVED" ] || SAVED="$SAVED-$$"   # two runs in one second
  mkdir -p "$CONFIG_BACKUPS"
  chmod 700 "$CONFIG_BACKUPS"
  mkdir -m 700 "$SAVED"
}

# --- the questions -----------------------------------------------------------------------
#
# One function for each, so that the summary can ask it again. --reconfigure
# uses them too; the values present are then the defaults.

q_hostname() {
  local offer=${HOST:-$(default_hostname)} text="The name people will type in their browser."
  if interactive && ! valid_hostname "$offer"; then
    offer=$(route_field src || true)
    text="$text"$'\n'"This server has no full name yet.${offer:+ Its address is enough for a test.}"
  fi
  intro HOSTNAME "$text"
  ask HOSTNAME "Public hostname" "$offer" chk_hostname
  HOST=$ANSWER
  check_dns "$HOST"
}

q_certificate() {
  local prompt="Certificate file (Enter = make one for testing)"
  KEEP_CERT=0
  if cert_can_stay; then KEEP_CERT=1 prompt="Certificate file [nginx/ssl/fullchain.crt, already here]"; fi
  intro TLS_CERT "Certificate for HTTPS: a PEM file with the full chain. Without one the installer
makes its own. That is enough for a test, but browsers will show a warning."
  ask TLS_CERT "$prompt" "" chk_certificate
  CERT=$ANSWER KEY=
  if [ -n "$CERT" ]; then
    KEEP_CERT=0
    ask TLS_KEY "Private key that belongs to it" "" chk_key
    KEY=$ANSWER
  fi
  review_certificate
}

q_data() {
  intro DATA_DIR "Databases, uploaded files, logs and backups go here. They grow with use."
  ask DATA_DIR "Data directory" "${DATA_DIR:-$DEFAULT_DATA_DIR}" chk_data_dir
  DATA_DIR=$ANSWER
  check_data_space "$DATA_DIR"
}

q_password() {
  intro ADMIN_PASSWORD 'Password of the first administrator, whose name is "admin". At least 12
characters. You do not see it while you type.'
  while :; do
    ask ADMIN_PASSWORD "Password (Enter = make one and show it at the end)" "" chk_password secret
    ADMIN_PASSWORD=$ANSWER
    [ -n "$ADMIN_PASSWORD" ] && [ "$GIVEN" -eq 0 ] || break
    read_answer "The same password again" "" secret
    [ "$ANSWER" != "$ADMIN_PASSWORD" ] || break
    complain "The two passwords are not the same. Please enter it again."
  done
  ADMIN_PASSWORD_GENERATED=0
  [ -n "$ADMIN_PASSWORD" ] || { ADMIN_PASSWORD=$(gen_password); ADMIN_PASSWORD_GENERATED=1; }
}

q_libreoffice() {
  intro LIBREOFFICE "LibreOffice lets the OCR service read Word, Excel and PowerPoint files. Without
it the image is much smaller. You can change this later."
  ask LIBREOFFICE "Include LibreOffice? (yes/no)" "$(yes_or_no "$LIBREOFFICE")" chk_yes_no
  if [ "$ANSWER" = yes ]; then LIBREOFFICE=true; else LIBREOFFICE=false; fi
}
yes_or_no() { if [ "$1" = true ]; then echo yes; else echo no; fi; }

# --- the questions about sign-in and groups -------------------------------------------------
#
# The values wait in NEW_<KEY of .env>. A provider's q_ function asks for its
# values and tries them; status 1 means that the person does not have them yet.

SSO=            # the provider that is set up in this run
LATER=          # the one that was left for later
SETTLED=        # the keys that are answered, while the others are asked again
ADMIN_EMAIL=    # of the person who gets the account admin at the first sign-in
DECIDES=mindrouter   # who decides about groups: mindrouter, both or entra
RULES=          # OBJECT-ID=GROUP OBJECT-ID=GROUP, the first that fits counts
ENTRA_ON=0      # 1: a running install has Entra already
NOW_RULES=0     # the number of rules it has
GROUP_LIST=     # the groups it has, a line each: name, space, title

fresh_groups() {  # those of a new database, without the administrators' (a test compares)
  printf '%s\n' "students Students" "staff Staff" "faculty Faculty" "researchers Researchers" "nerds Nerds" "other Other"
}

provider_keys() {  # what .env needs for a provider, all of it from questions
  case "$1" in
    entra) echo AZURE_AD_TENANT_ID AZURE_AD_CLIENT_ID AZURE_AD_CLIENT_SECRET ;;
    google) echo GOOGLE_SSO_CLIENT_ID GOOGLE_SSO_CLIENT_SECRET GOOGLE_SSO_HOSTED_DOMAIN ;;
    oidc) echo OIDC_SSO_ISSUER OIDC_SSO_CLIENT_ID OIDC_SSO_CLIENT_SECRET ;;
    saml) echo SAML_IDP_METADATA_URL ;;
  esac
}

# Provider and group answers that do not fit together end an unattended run
# before anything else happens.
check_sign_in_answers() {
  local name
  if given GROUP_RULES; then
    case "$(lower "$(answer GROUPS)")" in both|entra) ;; *) die "$EXIT_USAGE" "MR_INSTALL_GROUP_RULES needs MR_INSTALL_GROUPS=both or MR_INSTALL_GROUPS=entra" ;; esac
  fi
  if interactive || given SSO; then return 0; fi
  for name in $(usage | grep -oE 'MR_INSTALL_(ENTRA|GOOGLE|OIDC|SAML|GROUP)[A-Z_]*'); do
    case "$name" in *_GROUP*) [ ! -f "$STATE_FILE" ] || continue ;; esac   # may change alone
    ! given "${name#MR_INSTALL_}" || die "$EXIT_USAGE" "$name needs MR_INSTALL_SSO (entra, google, oidc or saml)"
  done
  [ "$MODE" != sso ] || { [ -f "$STATE_FILE" ] && given GROUPS; } || die "$EXIT_USAGE" "MR_INSTALL_SSO is missing (none, entra, google, oidc or saml)"
}

chk_provider() {
  [ "$(lower "$ANSWER")" != none ] || ANSWER=
  [ -n "$ANSWER" ] || return 0
  chk_choice || return 1
  if [ "$ANSWER" = google ] && is_ip "$HOST"; then WHY="Google does not accept an IP address. Give this host a name first."; return 1; fi
}

q_sign_in() {
  local prompt="Which one? (1-4, Enter = none for now)"
  [ -z "$SSO" ] || prompt="Which one? (1-4, or the word none)"
  CHOICES="entra google oidc saml"
  intro SSO 'People can sign in with the account they already have at your organization, if
MindRouter is registered there. "admin" can always sign in with the password.
  1  Microsoft Entra (Microsoft 365, Azure AD)
  2  Google Workspace
  3  OpenID Connect (Okta, Keycloak, Auth0, CILogon)
  4  SAML 2.0 (Shibboleth, AD FS)'
  ask SSO "$prompt" "$SSO" chk_provider
  SSO=$ANSWER LATER=
  [ -n "$SSO" ] && ! q_provider || return 0
  ok "$(provider_name "$SSO") is left for later. What to register there is shown again at the end."
  LATER=$SSO SSO=
}

q_provider() {  # the values of SSO; status 1, and nothing kept: later
  local key
  SETTLED=
  "q_$SSO" && return 0
  for key in $(provider_keys "$SSO"); do setv NEW "$key" ''; done
  return 1
}

# One value of a provider. Enter keeps the one that is there; where none is, it
# means "later", and an unattended run ends.
need() {  # answer-name KEY prompt check [secret]
  local hidden=${5:+hidden; } hint="Enter = I do not have it yet"
  case "$SETTLED" in *" $2 "*) return 0 ;; esac
  PRESENT=$(getv NEW "$2")
  [ -z "$PRESENT" ] || hint=${5:+Enter = keep the present one}
  ask "$1" "$3${hint:+ ($hidden$hint)}" "$PRESENT" "$4" "${5:-}"
  if [ -z "$ANSWER" ]; then
    interactive || die "$EXIT_USAGE" "MR_INSTALL_$1 is missing"
    return 1
  fi
  [ -z "$hidden" ] || [ "$GIVEN" -eq 1 ] || [ "$ANSWER" = "$PRESENT" ] || ok "${#ANSWER} characters"
  setv NEW "$2" "$ANSWER"
  SETTLED="$SETTLED $2 "
}

refuse() {  # answer-name KEY why: the next need() asks for this value again
  say "refused"
  if ! interactive || { [ "$RETYPE" -eq 0 ] && given "$1"; }; then die "$EXIT_USAGE" "MR_INSTALL_$1: $3"; fi
  complain "$3"
  setv NEW "$2" ''
  SETTLED=${SETTLED// $2 /}
  return 1
}

# What to do at the provider first. Short, when its values are there already.
steps() {  # provider
  local address
  address=$(redirect_address "$1")
  case "$1$(getv NEW AZURE_AD_CLIENT_SECRET)" in entra?*)
    cat <<EOF
At https://entra.microsoft.com , App registrations > your app:
  - Authentication: this redirect address must be there, exactly:
      $address
  - For a new secret: Certificates & secrets > New client secret. Copy its "Value"
    at once: it is shown only now. Write down when it expires.
EOF
    return ;;
  esac
  case "$1" in
    entra) cat <<EOF
MindRouter must be registered in Entra once. That needs the role "Cloud
Application Administrator"; a colleague who has it can do it for you. At
https://entra.microsoft.com :
  1. Entra ID > App registrations > New registration. Any name; accounts:
     "Single tenant only". Then Register.
  2. Authentication > Add Redirect URI > Web. Enter exactly:
       $address
  3. API permissions > Grant admin consent. Add no other permission.
  4. Certificates & secrets > New client secret. Copy its "Value" at once: it is
     shown only now. Write down when it expires; you need a new one by then.
  5. Overview: here are the two IDs for the next questions.
EOF
      ;;
    google) cat <<EOF
MindRouter must be registered at Google once. At https://console.cloud.google.com ,
menu "Google Auth Platform":
  1. Audience: "Internal" if everybody has an account in your Google Workspace,
     otherwise "External".
  2. Clients > Create client > Web application. Authorized redirect URI, exactly:
       $address
  3. Copy the client ID and the client secret at once. Google does not show the
     secret in full again.
EOF
      ;;
    oidc) cat <<EOF
At your provider, register a confidential web client (authorization code):
  Callback address:  $address
  Scopes:            openid profile email
  PKCE:              not required (MindRouter does not use it)
EOF
      ;;
    saml) cat <<EOF
Give these values to the administrator of your identity provider:
  Entity ID:    $(entity_id)
  Reply (ACS):  $address
  Assertions:   signed, not encrypted
  NameID:       persistent
  Attributes:   named mail, displayName and eduPersonPrincipalName
Encryption or other names: docs/sso-configuration.md.
EOF
      ;;
  esac
}

q_entra() {
  intro ENTRA_CLIENT_SECRET "$(steps entra)"$'\n'
  while :; do
    need ENTRA_TENANT_ID AZURE_AD_TENANT_ID "Directory (tenant) ID" chk_id || return 1
    need ENTRA_CLIENT_ID AZURE_AD_CLIENT_ID "Application (client) ID" chk_id || return 1
    need ENTRA_CLIENT_SECRET AZURE_AD_CLIENT_SECRET 'Client secret, the "Value"' chk_secret secret || return 1
    ! try_entra || return 0
  done
}

# Asks Microsoft for a token with the three values, and throws it away. The
# secret goes in on standard input.
try_entra() {
  local out code
  printf 'Asking Microsoft... ' >&3
  out=$(getv NEW AZURE_AD_CLIENT_SECRET | curl -s --max-time 15 \
    "https://login.microsoftonline.com/$(getv NEW AZURE_AD_TENANT_ID)/oauth2/v2.0/token" \
    -d grant_type=client_credentials --data-urlencode "client_id=$(getv NEW AZURE_AD_CLIENT_ID)" \
    --data-urlencode client_secret@- --data-urlencode "scope=https://graph.microsoft.com/.default" 2>/dev/null) || out=
  case "$out" in *'"access_token"'*) say "ok: the tenant, the app and the secret are right"; return 0 ;; esac
  code=$(printf '%s' "$out" | sed -n 's/.*"error_codes": *\[\([0-9]*\).*/\1/p')
  case "$code" in
    90002) refuse ENTRA_TENANT_ID AZURE_AD_TENANT_ID "There is no organization with this tenant ID. (AADSTS90002)" ;;
    700016) refuse ENTRA_CLIENT_ID AZURE_AD_CLIENT_ID "Your organization has no app with this client ID. (AADSTS700016)" ;;
    7000215) refuse ENTRA_CLIENT_SECRET AZURE_AD_CLIENT_SECRET "The IDs are right, but the secret is wrong. Copy the column \"Value\", not \"Secret ID\". (AADSTS7000215)" ;;
    7000222) refuse ENTRA_CLIENT_SECRET AZURE_AD_CLIENT_SECRET "The secret has expired. Make a new client secret in Entra. (AADSTS7000222)" ;;
    '') say "no answer"
      complain "This server cannot reach login.microsoftonline.com. MindRouter needs that address and"$'\n'"graph.microsoft.com, or nobody can sign in with Entra." ;;
    *) say "not clear"; complain "Microsoft answered with the number $code: https://login.microsoftonline.com/error?code=$code" ;;
  esac
}

q_google() {
  local domain=
  [ -z "$(getv NEW GOOGLE_SSO_CLIENT_SECRET)" ] || { domain=$(getv NEW GOOGLE_SSO_HOSTED_DOMAIN); domain=${domain:-anyone}; }
  intro GOOGLE_CLIENT_SECRET "$(steps google)"$'\n'
  need GOOGLE_CLIENT_ID GOOGLE_SSO_CLIENT_ID "Client ID" chk_google_id || return 1
  need GOOGLE_CLIENT_SECRET GOOGLE_SSO_CLIENT_SECRET "Client secret" chk_secret secret || return 1
  intro GOOGLE_DOMAIN "People with an account of which Google Workspace domain may sign in? Without a
domain, everybody with a Google account gets an account here."
  ask GOOGLE_DOMAIN 'Domain, such as your-site.edu (or the word "anyone")' "$domain" chk_domain
  [ "$ANSWER" != anyone ] || ANSWER=
  setv NEW GOOGLE_SSO_HOSTED_DOMAIN "$ANSWER"
  ok "noted; the first sign-in shows whether the secret is right"
}

q_oidc() {
  intro OIDC_CLIENT_SECRET "$(steps oidc)"$'\n'
  while :; do
    need OIDC_ISSUER OIDC_SSO_ISSUER "Issuer address, https://..." chk_address || return 1
    ! try_oidc || break
  done
  need OIDC_CLIENT_ID OIDC_SSO_CLIENT_ID "Client ID" chk_text || return 1
  need OIDC_CLIENT_SECRET OIDC_SSO_CLIENT_SECRET "Client secret" chk_secret secret || return 1
  ok "noted; the first sign-in shows whether the secret is right"
}

# Reads a provider's public page into PAGE. Without an answer: a warning, and
# the value is kept.
PAGE=
read_page() {  # url [options for curl]
  printf 'Reading %s... ' "$1" >&3
  PAGE=$(curl -s --max-time 15 -w '\n%{http_code}' "$@" 2>/dev/null) || PAGE=$'\n000'
  case "${PAGE##*$'\n'}" in
    000|5??) say "no answer"; warn "MindRouter needs this address, or nobody can sign in."; return 1 ;;
  esac
}

try_oidc() {  # the app insists on the same: backend/app/dashboard/sso/oidc.py
  local issuer page
  issuer=$(getv NEW OIDC_SSO_ISSUER)
  issuer=${issuer%/}
  read_page "$issuer/.well-known/openid-configuration" || return 0
  page=$(printf '%s' "$PAGE" | tr -d '[:cntrl:]' | sed 's,\\/,/,g' | sed -n 's/.*"authorization_endpoint" *: *"\([^"]*\)".*/\1/p')
  case "$(lower "$page")/" in
    /) refuse OIDC_ISSUER OIDC_SSO_ISSUER "There is no OpenID Connect provider at this address." ;;
    "$(lower "$(printf '%s' "$issuer" | cut -d/ -f1-3)")"/*) say "ok" ;;
    *) refuse OIDC_ISSUER OIDC_SSO_ISSUER "The sign-in page of this provider is $page. MindRouter accepts it only on the host of the issuer address." ;;
  esac
}

q_saml() {
  intro SAML_METADATA_URL "$(steps saml)"$'\n'
  while :; do
    need SAML_METADATA_URL SAML_IDP_METADATA_URL "Metadata address of your identity provider, https://..." chk_address || return 1
    ! try_saml || return 0
  done
}

try_saml() {
  local providers
  read_page "$(getv NEW SAML_IDP_METADATA_URL)" -L || return 0
  providers=$(printf '%s' "$PAGE" | tr '\r\n\t' '   ' | { grep -oE '<([A-Za-z0-9_.-]+:)?EntityDescriptor ' || true; } | wc -l)
  case "$((providers)):$PAGE" in
    1:*IDPSSODescriptor*) say "ok" ;;
    [01]:*) refuse SAML_METADATA_URL SAML_IDP_METADATA_URL "There is no metadata of an identity provider at this address." ;;
    *) refuse SAML_METADATA_URL SAML_IDP_METADATA_URL "This metadata is for $((providers)) servers. MindRouter needs an address with your identity provider alone." ;;
  esac
}

# Whoever signs in with the email address of an account gets that account. So
# this is asked only where the provider answers for the addresses.
asks_email() {
  case "$SSO" in entra|saml) ;; google) [ -n "$(getv NEW GOOGLE_SSO_HOSTED_DOMAIN)" ] ;; *) return 1 ;; esac
}

q_email() {
  local prompt="Your email address (Enter = nobody for now)" which=
  asks_email || given ADMIN_EMAIL || { ADMIN_EMAIL=; return 0; }   # a given address counts everywhere
  [ -z "$ADMIN_EMAIL" ] || prompt="Your email address (or the word none)"
  [ "$SSO" != entra ] || which=$'\n''Enter the one that your profile in Entra shows as "Email". It can differ from
the name you type to sign in.'
  intro ADMIN_EMAIL 'Your own email address at your organization. Whoever signs in with it gets the
account "admin" with all its rights. Everybody else starts as an ordinary user.'"$which"
  ask ADMIN_EMAIL "$prompt" "$ADMIN_EMAIL" chk_email
  ADMIN_EMAIL=$ANSWER
}

q_groups() {
  local offer=1
  case "$DECIDES" in both) offer=2 ;; entra) offer=3 ;; esac
  RULES=
  if [ "$SSO" != entra ] && [ "$ENTRA_ON" -eq 0 ]; then
    DECIDES=mindrouter
    if ! interactive && given GROUPS && [ "$(lower "$(answer GROUPS)")" != mindrouter ]; then
      die "$EXIT_USAGE" "MR_INSTALL_GROUPS=$(answer GROUPS) needs sign-in with Microsoft Entra (MR_INSTALL_SSO=entra)"
    fi
    return 0
  fi
  local other=
  [ ! -f "$STATE_FILE" ] || other=$(group_title "$(env_value AZURE_AD_DEFAULT_GROUP)")
  other=${other:-Other}
  intro GROUPS 'Each person is in one MindRouter group, which sets how much they may use. Who
decides which group that is? You can change this at any time.
  1  MindRouter. New people are put into Students, Faculty or Staff by their job
     title in Entra, all others into '"$other"'. Later you can move them.
  2  Entra rules, with exceptions. You say which Entra group belongs to which
     MindRouter group. That is looked up each time a person signs in. If you
     choose a group for somebody by hand, your choice counts.
  3  Entra rules only. As 2, but without exceptions: whoever is in none of the
     Entra groups gets '"$other."
  CHOICES="mindrouter both entra"
  ask GROUPS "Who decides? (1-3)" "$offer" chk_choice
  DECIDES=$ANSWER
  [ "$DECIDES" = mindrouter ] || q_rules
}

chk_rule() {  # the Entra group of a rule; blank: no more rules
  [ -n "$ANSWER" ] || return 0
  PRESENT=
  chk_id || return 1
  case " $RULES" in *" $ANSWER="*) WHY="There is a rule for this Entra group already." ;; esac
  [ -z "$WHY" ]
}

chk_group() { [ -n "$ANSWER" ] || ANSWER=-; chk_choice; }

group_title() { printf '%s\n' "$GROUP_LIST" | awk -v name="$1" '$1 == name {sub(/^[^ ]* /, ""); print}'; }

q_rules() {
  local id name text='' n=0 enough="no rules yet"
  GROUP_LIST=${GROUP_LIST:-$(fresh_groups)}
  CHOICES=$(printf '%s\n' "$GROUP_LIST" | cut -d' ' -f1 | tr '\n' ' ')
  if [ "$RETYPE" -eq 0 ] && given GROUP_RULES || ! interactive; then read_rules; return; fi
  for name in $CHOICES; do n=$((n + 1)) text="$text  $n $(group_title "$name")"; done
  text=$(printf 'These people get:%s' "$text" | fold -s -w 74 | sed 's/^ */      /; s/ *$//')
  say ""
  say 'Now the rules. If a person fits several, the first one counts, so begin with the
group that may use the most. Enter the "Object ID" of each Entra group; it is at
Entra ID > Groups > All groups > the group. Use only groups that people cannot
join by themselves.'
  for ((n = 1; n <= 20; n++)); do
    say ""
    ask - "Rule $n: Object ID of the Entra group (Enter = $enough)" "" chk_rule
    [ -n "$ANSWER" ] || break
    id=$ANSWER enough="no more rules"
    say "$text"
    ask - "      Which MindRouter group? (1-$(printf '%s\n' "$GROUP_LIST" | wc -l | tr -d ' '))" "" chk_group
    RULES="$RULES$id=$ANSWER "
  done
  [ -z "$RULES" ] || return 0
  DECIDES=mindrouter
  ok "no rules yet, so MindRouter decides for now. Add rules and switch over here:"
  say "      https://$HOST/admin/group-rules"
}

read_rules() {  # those that were given up front
  local given_rules rule
  given_rules=$(answer GROUP_RULES || true)
  set -f   # no file names for a *
  for rule in $given_rules; do
    WHY='' GIVEN=1 ANSWER=${rule%%=*} ANSWER=${ANSWER:--}
    if chk_rule; then ANSWER=${rule#*=}; chk_choice || true; fi
    [ -z "$WHY" ] || die "$EXIT_USAGE" "MR_INSTALL_GROUP_RULES: $rule: $WHY"
    RULES="$RULES$(lower "${rule%%=*}")=$ANSWER "
  done
  set +f
  [ "$(printf '%s' "$RULES" | wc -w)" -le 20 ] || die "$EXIT_USAGE" "MR_INSTALL_GROUP_RULES: there can be at most 20 rules"
  [ -n "$RULES" ] || [ "$NOW_RULES" -gt 0 ] || die "$EXIT_USAGE" "MR_INSTALL_GROUP_RULES is missing: MR_INSTALL_GROUPS=$DECIDES needs at least one rule"
}

decides_title() {
  case "$1" in both) echo "Entra rules, with exceptions" ;; entra) echo "Entra rules only" ;; *) echo "MindRouter decides" ;; esac
}

plan_rules() {
  local rule n=0
  for rule in $RULES; do
    n=$((n + 1))
    say "$(printf '       %-14sEntra group %s: %s' "rule $n" "${rule%%=*}" "$(group_title "${rule#*=}")")"
  done
}

PLAN_LINES=   # how many lines of the summary can be changed
plan() {
  local cert=$CERT admin=", with your password" sign_in='"admin" with the password'
  if [ "$KEEP_CERT" -eq 1 ]; then cert="nginx/ssl/fullchain.crt, already here"; fi
  if [ "$ADMIN_PASSWORD_GENERATED" -eq 1 ]; then admin="; the password is made now and shown at the end"; fi
  say ""
  say "Please check. Nothing has been changed yet."
  say "  1  Address         https://$HOST"
  say "  2  Certificate     ${cert:-made by the installer, for testing}"
  say "  3  Data            $DATA_DIR"
  say "  4  Administrator   admin$admin"
  say "  5  LibreOffice     $(yes_or_no "$LIBREOFFICE")"
  PLAN_LINES=6
  [ -z "$SSO" ] || sign_in="$(provider_name "$SSO"), and $sign_in"
  say "  6  Sign-in         $sign_in${LATER:+ ($(provider_name "$LATER") later)}"
  [ -n "$SSO" ] && { asks_email || [ -n "$ADMIN_EMAIL" ]; } || return 0
  PLAN_LINES=7
  if [ -n "$ADMIN_EMAIL" ]; then say "  7  Your email      $ADMIN_EMAIL gets the account \"admin\""
  else say '  7  Your email      not given: nobody gets the account "admin" by signing in'; fi
  [ "$SSO" = entra ] || return 0
  PLAN_LINES=8
  say "  8  Groups          $(decides_title "$DECIDES")"
  plan_rules
}

change_line() {  # number: asks the question behind that line of the summary again
  local before=$SSO asked=0
  ! asks_email || asked=1
  case "$1" in
    1) q_hostname
      review_certificate
      if [ "$SSO" = google ] && is_ip "$HOST"; then warn "Google does not accept an IP address, so this sign-in is left out."; SSO=
      elif [ -n "$SSO" ]; then ok "this address must be registered at $(provider_name "$SSO"): $(redirect_address "$SSO")$([ "$SSO" != saml ] || echo " (entity ID $(entity_id))")"; fi ;;
    2) q_certificate ;;
    3) q_data ;;
    4) q_password ;;
    5) q_libreoffice ;;
    6) q_sign_in ;;
    7) q_email ;;
    8) q_groups ;;
  esac
  if ! asks_email; then given ADMIN_EMAIL || ADMIN_EMAIL=
  elif [ "$SSO" != "$before" ] || [ "$asked" -eq 0 ]; then q_email; fi
  [ "$SSO" = "$before" ] || q_groups
}

chk_go() {
  [[ $ANSWER =~ ^[1-9]$ ]] && [ "$ANSWER" -le "$PLAN_LINES" ] && return 0
  case "$ANSWER" in [0-9]*) false ;; *) chk_yes_no ;; esac || { WHY="Please type yes, no or a number from 1 to $PLAN_LINES."; return 1; }
}

# The summary and the last question, when anything was typed. A run that got
# all answers up front goes on without.
go_ahead() {
  local rest=" and asks nothing more."
  if [ "$(id -u)" -ne 0 ]; then
    if [ "$DOCKER" != docker ]; then rest=". sudo may ask for your password again."
    elif ! sudo -n true 2>/dev/null; then rest=". sudo may ask for your password."; fi
  fi
  while [ "$TYPED" -eq 1 ]; do
    plan
    say ""
    say "The installation takes a while$rest"
    drop_typed_ahead
    RETYPE=1
    ask - "Install now? (yes, no, or a number to change that line)" yes chk_go
    case "$ANSWER" in
      yes) break ;;
      no) say "Nothing was changed."; exit "$EXIT_REFUSED" ;;
      *) change_line "$ANSWER" ;;
    esac
  done
  RETYPE=0
}

ask_everything() {
  if interactive; then
    say ""
    say "First come a few questions, then a summary. Nothing is changed until you say yes"
    say "to the summary. Enter takes what is in [brackets]. Ctrl+C stops."
    STOP_TEXT="Nothing was changed, and your answers were not kept."
    drop_typed_ahead
  fi
  q_hostname
  q_certificate
  q_data
  q_password
  q_libreoffice
  q_sign_in
  q_email
  q_groups
  go_ahead
}

# --- install ----------------------------------------------------------------------------

# Files of an earlier try that no stack uses (detection found none): kept, but
# not used, since copied example values would win over the answers.
set_aside_leftovers() {
  [ -f "$ENV_FILE" ] || [ -f "$KEY_FILE" ] || return 0
  new_config_backup install
  if [ -f "$ENV_FILE" ]; then
    cp -p "$ENV_FILE" "$SAVED/env"
    warn "the existing .env was saved as $SAVED/env; a new one replaces it"
  fi
  if [ -f "$KEY_FILE" ]; then
    mv "$KEY_FILE" "$SAVED/admin_api_key"
    warn "the existing .admin_api_key is now $SAVED/admin_api_key; a new one replaces it"
  fi
}

provider_settings() {  # the values of SSO as settings for a new .env
  local key
  [ -n "$SSO" ] || return 0
  for key in $(provider_keys "$SSO"); do setv MRO "$key" "$(env_quote "$(getv NEW "$key")")"; done
  [ "$SSO" != saml ] || setv MRO SAML_SP_ENTITY_ID "$(entity_id)"
}

say_answers_unused() {
  if given SSO || given GROUPS; then
    say "The answers for sign-in and groups are for a first install and for --sso. This run leaves both as they are."
  fi
}

do_install() {  # [resume]
  local resuming=0
  [ "${1:-}" != resume ] || resuming=1
  if [ "$resuming" -eq 1 ]; then
    load_state_answers
    say "Carrying on with the install that stopped before it finished ($HOST)."
    say_answers_unused
    SSO=$(providers_on)
    SSO=${SSO%%$'\n'*}
    ADMIN_EMAIL=$(state_get PENDING_ADMIN_EMAIL)
    DECIDES=$(state_get PENDING_GROUPS)
    DECIDES=${DECIDES:-mindrouter}
    RULES=$(state_get PENDING_GROUP_RULES)
    ! given ADMIN_EMAIL || q_email
    preflight "$DATA_DIR" "$HOST" 0
    [ -s "$KEY_FILE" ] || q_password
    [ -s "$CERT_FILE" ] && [ -s "$CERT_KEY" ] || KEEP_CERT=0
  else
    say "This installs MindRouter on this host."
    check_sign_in_answers
    preflight "" "" 0
    ask_everything
    PROJECT=$(default_project)
    STOP_TEXT="Nothing is installed yet, and your answers were not kept."
    say ""
    set_aside_leftovers
  fi
  # Before .env: a run that stops here leaves nothing that the next one would
  # take for an install.
  run_step "Creating the data directories under $DATA_DIR" as_root mkdir -p \
    "$DATA_DIR/artifacts" "$DATA_DIR/chat_files" "$DATA_DIR/video" "$DATA_DIR/mesh" "$DATA_DIR/logs" \
    "$DATA_DIR/mariadb" "$DATA_DIR/archive-db"
  if [ "$KEEP_CERT" -eq 0 ]; then install_certificate; else ok "the certificate in nginx/ssl stays"; fi
  printf 'Writing .env... ' >&3
  OLD_KEYS=
  if [ "$resuming" -eq 1 ]; then load_existing   # keeps the passwords the databases were created with
  else provider_settings; fi
  resolve_settings
  RESUME=install
  trap '' INT TERM HUP   # .env without .install-state would look like an install made by hand
  write_env
  write_state install "$(repo_version)"
  trap stopped INT TERM HUP
  say "done"
  ensure_backups_dir
  build_app
  check_config
  pull_images
  start_databases
  migrate
  [ -s "$KEY_FILE" ] || create_admin
  # Before anybody can sign in and get another group.
  [ -z "$RULES" ] || save_groups || die "$EXIT_FAILED" "the rules for groups were not saved: $WHY
Start ./install.sh again to try it once more. To go on without rules, first take the two lines
with PENDING_GROUP out of .install-state."
  start_all
  RESUME=
  write_state install "$(repo_version)"
  verify
  [ -z "$SSO" ] || check_sign_in "$SSO"
  summary install
}

# --- adopt ------------------------------------------------------------------------------

mount_source() {  # service target -> "volume:<name>", a path, or nothing
  local cid
  cid=$(compose ps -a -q "$1" 2>/dev/null | head -n 1)
  [ -n "$cid" ] || return 1
  $DOCKER inspect --format '{{range .Mounts}}{{.Destination}}|{{if eq .Type "volume"}}volume:{{.Name}}{{else}}{{.Source}}{{end}}{{"\n"}}{{end}}' "$cid" 2>/dev/null \
    | awk -F'|' -v t="$2" '$1 == t {print $2}'
}

do_adopt() {
  case "$EXISTING_FILES" in
    ''|*"$COMPOSE_NAME"*) ;;
    *) die "$EXIT_REFUSED" "the MindRouter containers here were started from $EXISTING_FILES
not from $COMPOSE_NAME. The installer manages only the production stack in
$COMPOSE_NAME, so it leaves this install alone. Nothing was changed." ;;
  esac
  say_answers_unused
  PROJECT=$EXISTING_PROJECT
  OLD_KEYS=
  load_existing
  hasv MRO MYSQL_PASSWORD || die "$EXIT_REFUSED" "no MYSQL_PASSWORD in .env or .env.prod; the databases already have one, so it cannot be generated"
  hasv MRO REDIS_PASSWORD || die "$EXIT_REFUSED" "no REDIS_PASSWORD in .env; add the one the stack uses"
  local url art
  url=$(as_compose "$(getv MRO APP_BASE_URL)")
  HOST=${url#https://}; HOST=${HOST#http://}; HOST=${HOST%%/*}; HOST=${HOST%%:*}
  valid_hostname "$HOST" || { HOST=; q_hostname; }
  if ! hasv MRO INSTALL_LIBREOFFICE || is_yes "$(as_compose "$(getv MRO INSTALL_LIBREOFFICE)")"; then LIBREOFFICE=true; else LIBREOFFICE=false; fi
  [ -s "$SSL_DIR/fullchain.crt" ] && [ -s "$SSL_DIR/server.key" ] || die "$EXIT_REFUSED" "no certificate in nginx/ssl/ (fullchain.crt and server.key)"
  CERT_KIND=$(cert_kind "$CERT_FILE")
  art=$(as_compose "$(getv MRO ARTIFACT_HOST_PATH)")
  DATA_DIR=$(dirname "${art:-/opt/mindrouter/artifacts}")

  preflight "$DATA_DIR" "$HOST" 0

  # Where the data is mounted today. Settings that were never written down
  # are recorded as the directories in use, so nothing moves.
  local svc target var def cur expected problems='' copy='' app_cid
  app_cid=$(compose ps -a -q app 2>/dev/null | head -n 1)
  while read -r svc target var def; do
    cur=$(mount_source "$svc" "$target" || true)
    if hasv MRO "$var"; then expected=$(as_compose "$(getv MRO "$var")"); else expected=$def; fi
    [ "${expected#volume:}" = "$expected" ] || expected="volume:${PROJECT}_${expected#volume:}"
    if [ -z "$cur" ]; then
      if [ "$svc" = app ]; then
        [ -z "$app_cid" ] || copy="$copy $target=$expected"
        hasv MRO "$var" || { setv MRO "$var" "$expected"; OLD_KEYS="$OLD_KEYS $var"; }
      elif [ "${expected#volume:}" = "$expected" ] && $DOCKER volume ls -q 2>/dev/null | has_line -x "${PROJECT}_${def#volume:}"; then
        problems="$problems\n  $svc would use $expected, but its data is in the volume ${PROJECT}_${def#volume:}"
      fi
    elif [ "$cur" = "$expected" ]; then
      if [ "${cur#volume:}" = "$cur" ] && ! hasv MRO "$var"; then setv MRO "$var" "$cur"; OLD_KEYS="$OLD_KEYS $var"; fi
    elif [ "${cur#volume:}" = "$cur" ] && ! hasv MRO "$var"; then
      setv MRO "$var" "$cur"; OLD_KEYS="$OLD_KEYS $var"
    else
      problems="$problems\n  $svc $target is ${cur#volume:} today, but the settings would make it ${expected#volume:}"
    fi
  done <<EOF
$(mount_table)
EOF
  [ -z "$problems" ] || die "$EXIT_REFUSED" "taking over would move data:$(printf '%b' "$problems")
Fix .env first (deploy/DEPLOYMENT.md, \"Upgrading an install from before 2.9.124\"). Nothing was changed."
  art=$(as_compose "$(getv MRO ARTIFACT_HOST_PATH)")
  DATA_DIR=$(dirname "$art")

  local old_db new_db
  old_db=$(image_of_running mariadb || true)
  new_db=$(compose config --images mariadb 2>/dev/null | head -n 1 || true)

  say ""
  say "Found a MindRouter install made without this installer:$(printf '%s' "$EXISTING_WHY" | tr ';' ',' | sed 's/,$//')."
  say "Taking it over keeps every password, setting and file where it is. It backs up"
  say "the settings files and both databases, then upgrades in place to the code"
  say "checked out here ($(repo_version)). The app is down for a few minutes."
  if [ -n "$old_db" ] && [ -n "$new_db" ] && [ "$old_db" != "$new_db" ]; then
    say "MariaDB is upgraded too, $old_db -> $new_db. To keep $old_db for now, stop"
    say "here and add MARIADB_IMAGE_TAG=${old_db#*:} to .env (deploy/DEPLOYMENT.md, \"Upgrading MariaDB\")."
  fi
  [ -z "$copy" ] || say "Videos and meshes inside the app container are copied out to the data directory."
  confirm "Take over this install?" || die "$EXIT_REFUSED" "not taken over. Nothing was changed. (Non-interactive: pass --yes.)"

  # Back up the settings files, then write the merged .env.
  STOP_TEXT=$CARRY_ON
  new_config_backup adopt
  local cfg=$SAVED
  [ ! -f "$ENV_FILE" ] || cp -p "$ENV_FILE" "$cfg/env"
  [ ! -f "$LEGACY_ENV_FILE" ] || cp -p "$LEGACY_ENV_FILE" "$cfg/env.prod"
  ok "settings files backed up to $cfg"
  ADOPTED=yes
  resolve_settings
  write_env
  [ ! -f "$LEGACY_ENV_FILE" ] || mv "$LEGACY_ENV_FILE" "$cfg/env.prod.merged"
  ok ".env written$([ ! -f "$cfg/env.prod" ] || echo ", with the settings from .env.prod (moved to $cfg)")"

  # Videos and meshes lived inside the app container before 2.9.124.
  local item path
  for item in $copy; do
    target=${item%%=*}; path=${item#*=}
    as_root mkdir -p "$path"
    # shellcheck disable=SC2086  # $DOCKER may be "sudo docker"
    run_step "Copying $target out of the app container to $path" as_root $DOCKER cp "$app_cid:$target/." "$path/"
    as_root chown -R 1000:1000 "$path"
  done

  BACKUP_DIR=$(new_backup_dir adopt)
  cp -p "$ENV_FILE" "$BACKUP_DIR/env"
  [ ! -f "$cfg/env.prod" ] || cp -p "$cfg/env.prod" "$BACKUP_DIR/env.prod"
  git -C "$REPO_DIR" rev-parse HEAD >"$BACKUP_DIR/commit" 2>/dev/null || true
  RESUME=adopt
  write_state adopt "$(repo_version)"
  apply_upgrade adopt
}

# --- upgrade ----------------------------------------------------------------------------

load_state_answers() {
  HOST=$(state_get HOSTNAME)
  DATA_DIR=$(state_get DATA_DIR)
  CERT_KIND=$(state_get CERTIFICATE)
  # A real certificate may have been copied over the installer's own.
  [ "$CERT_KIND" != self-signed ] || [ ! -s "$CERT_FILE" ] || CERT_KIND=$(cert_kind "$CERT_FILE")
  LIBREOFFICE=$(env_value INSTALL_LIBREOFFICE) LIBREOFFICE=${LIBREOFFICE:-$(state_get LIBREOFFICE)}
  if is_yes "$LIBREOFFICE"; then LIBREOFFICE=true; else LIBREOFFICE=false; fi
  PROJECT=$(env_value COMPOSE_PROJECT_NAME) PROJECT=${PROJECT:-$(state_get COMPOSE_PROJECT_NAME)}
  [ -n "$PROJECT" ] || PROJECT=$(default_project)
  ADOPTED=$(state_get ADOPTED)
  [ -f "$ENV_FILE" ] || die "$EXIT_REFUSED" ".install-state exists but .env does not; restore .env from your backup"
}

newest_tag() {
  local t best=
  for t in $(git -C "$REPO_DIR" tag -l 'v[0-9]*'); do
    [[ $t =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || continue
    if [ -z "$best" ] || ver_ge "${t#v}" "${best#v}"; then best=$t; fi
  done
  printf '%s' "$best"
}

# The git ref to upgrade to: a tag, else a branch on origin, else a commit.
resolve_ref() {  # ref -> full ref
  if git -C "$REPO_DIR" rev-parse -q --verify "refs/tags/$1^{commit}" >/dev/null; then printf 'refs/tags/%s' "$1"
  elif git -C "$REPO_DIR" rev-parse -q --verify "refs/remotes/origin/$1^{commit}" >/dev/null; then printf 'refs/remotes/origin/%s' "$1"
  elif git -C "$REPO_DIR" rev-parse -q --verify "$1^{commit}" >/dev/null; then printf '%s' "$1"
  else return 1; fi
}

do_upgrade() {
  say_answers_unused
  load_state_answers
  local current target ref full old_commit new_commit
  current=$(repo_version)
  preflight "$DATA_DIR" "" 1
  say ""
  run_step "Fetching releases" git -C "$REPO_DIR" fetch --tags --force origin
  ref=${REF:-$(newest_tag)}
  if [ -z "$REF" ] && { [ -z "$ref" ] || ver_ge "$current" "${ref#v}"; }; then
    # A plain run moves only forward, to a release newer than this one.
    say "No release newer than $current (newest: ${ref:-none}). Checking the install."
    verify
    summary status
    return
  fi
  full=$(resolve_ref "$ref") || die "$EXIT_USAGE" "no such release, branch or commit: $ref"
  target=$(repo_version "$full")
  old_commit=$(git -C "$REPO_DIR" rev-parse HEAD)
  new_commit=$(git -C "$REPO_DIR" rev-parse "$full^{commit}")
  if [ "$old_commit" = "$new_commit" ]; then
    say "Already at $current ($ref). Checking the install."
    verify
    summary status
    return
  fi
  ver_ge "$target" "$current" || die "$EXIT_REFUSED" "$ref is $target, older than the installed $current; the installer does not downgrade"
  git -C "$REPO_DIR" cat-file -e "$new_commit:install.sh" 2>/dev/null || die "$EXIT_REFUSED" "$ref has no install.sh"
  say "Upgrading $current -> $target ($ref)."

  BACKUP_DIR=$(new_backup_dir "upgrade-from-$current")
  cp -p "$ENV_FILE" "$BACKUP_DIR/env"
  [ ! -f "$LEGACY_ENV_FILE" ] || cp -p "$LEGACY_ENV_FILE" "$BACKUP_DIR/env.prod"
  cp -p "$STATE_FILE" "$BACKUP_DIR/install-state"
  printf '%s\n' "$old_commit" >"$BACKUP_DIR/commit"
  keep_image "$current-rollback"
  RESUME=upgrade FROM_VERSION=$current RESUME_COMMIT=$new_commit
  # The state and the checkout change together: no stop between them, and when
  # git fails, nothing is left to carry on with. Git catches these signals even
  # when they are ignored here, so it runs apart.
  trap '' INT TERM HUP PIPE
  write_state upgrade "$current"
  ( run_step "Checking out $ref" apart git -C "$REPO_DIR" checkout --quiet "$new_commit" ) \
    || [ "$(git -C "$REPO_DIR" rev-parse HEAD)" = "$new_commit" ] \
    || { cp -p "$BACKUP_DIR/install-state" "$STATE_FILE"; exit "$EXIT_FAILED"; }
  trap stopped INT TERM HUP PIPE

  # The new release finishes with its own installer, which knows the
  # settings that release added.
  local next
  next=(--upgrade-continue --from "$current" --backup-dir "$BACKUP_DIR" --no-banner)
  [ "$NONINTERACTIVE" -eq 0 ] || next+=(--non-interactive)
  [ -z "$ANSWERS_FILE" ] || next+=(--answers "$ANSWERS_FILE")
  [ "$JSON" -eq 0 ] || next+=(--json)
  [ "$ASSUME_YES" -eq 0 ] || next+=(--yes)
  [ "$SKIP_BACKUP" -eq 0 ] || next+=(--skip-backup)
  exec "$REPO_DIR/install.sh" "${next[@]}"
}

continue_upgrade() {
  STOP_TEXT=$CARRY_ON
  load_state_answers
  RESUME=upgrade
  RESUME_COMMIT=$(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || true)
  [ -n "$FROM_VERSION" ] || FROM_VERSION=$(state_get RESUME_FROM)
  [ -n "$BACKUP_DIR" ] || BACKUP_DIR=$(state_get RESUME_BACKUP_DIR)
  [ -n "$BACKUP_DIR" ] && [ -d "$BACKUP_DIR" ] || die "$EXIT_FAILED" "the upgrade's backup directory ${BACKUP_DIR:-(none)} is missing"
  add_new_settings
  apply_upgrade upgrade
}

# Carries on with a run that stopped before it finished (the state says which).
resume_run() {
  STOP_TEXT=$CARRY_ON
  local what
  what=$(state_get RESUME)
  FROM_VERSION=$(state_get RESUME_FROM)
  BACKUP_DIR=$(state_get RESUME_BACKUP_DIR)
  case "$what" in
    install) do_install resume ;;
    adopt)
      load_state_answers
      say "Carrying on with taking over this install, which stopped before it finished."
      preflight "$DATA_DIR" "$HOST" 0
      RESUME=adopt
      apply_upgrade adopt ;;
    upgrade)
      local head
      head=$(git -C "$REPO_DIR" rev-parse HEAD)
      [ "$head" = "$(state_get RESUME_COMMIT)" ] || die "$EXIT_REFUSED" "an upgrade from $FROM_VERSION stopped before it finished, and the checkout has moved since. Check out $(state_get RESUME_COMMIT) to finish it, or put back the previous release ($BACKUP_DIR has its commit and settings)."
      say "Carrying on with the upgrade from $FROM_VERSION, which stopped before it finished."
      preflight "$DATA_DIR" "" 0
      continue_upgrade ;;
    *) die "$EXIT_FAILED" ".install-state has RESUME=$what, which this installer does not know" ;;
  esac
}

apply_upgrade() {  # mode
  build_app
  check_config
  backup_databases "$BACKUP_DIR"
  pull_images
  start_databases
  migrate
  start_all
  RESUME=
  write_state "$1" "$(repo_version)"
  verify
  summary "$1"
  if [ "$JSON" -eq 0 ] && [ -n "$FROM_VERSION" ]; then
    rollback_note "$FROM_VERSION" "$BACKUP_DIR" "$(cat "$BACKUP_DIR/commit" 2>/dev/null || echo '<previous commit>')"
  fi
}

# --- changing a running install -----------------------------------------------------------

CHANGES=()       # what goes into .env: key, value, key, value...
REBUILD=0        # 1: LibreOffice comes into the image, or leaves it
MUST_ANSWER=1    # 0: https did not answer before the change either

will_set() {  # key value: for the next change_settings, unless .env has it already
  local quoted
  [ "$(env_value "$1")" != "$2" ] || return 0
  quoted=$(env_quote "$2") || die "$EXIT_USAGE" "$1 must not contain a single quote, a backslash or a line end"
  CHANGES+=("$1" "$quoted")
}

# Changes .env (CHANGES), the certificate (unless KEEP_CERT) and the image
# (REBUILD) of a running install, and restarts only the app and nginx. Whatever
# fails or is stopped on the way, all of it is put back: see undo_change.
change_settings() {  # label
  local svc version down=0
  for svc in mariadb mariadb-archive redis; do [ "$(health "$svc")" = healthy ] || down=1; done
  [ "$down" -eq 0 ] || run_step "Starting MindRouter as it is, since it does not run" compose up -d --no-recreate
  new_config_backup "$1"
  cp -p "$ENV_FILE" "$SAVED/env"
  UNDO_DIR=$SAVED
  # First the image, which can take long: until the state has UNDO_DIR,
  # nothing else was touched.
  if [ "$REBUILD" -eq 1 ]; then
    keep_image undo
    : >"$SAVED/image"
    build_app --build-arg "INSTALL_LIBREOFFICE=$LIBREOFFICE"
  fi
  STOP_TEXT=
  state_set UNDO_DIR "$UNDO_DIR"
  [ "$KEEP_CERT" -eq 1 ] || install_certificate
  [ ${#CHANGES[@]} -eq 0 ] || env_set "$ENV_FILE" "${CHANGES[@]}"
  check_config "MindRouter cannot run with these settings"
  : >"$SAVED/restarted"
  run_step "Restarting MindRouter" compose up -d --no-deps app
  wait_healthy app
  run_step "Restarting nginx" compose restart nginx
  wait_https
  version=$(running_version)
  trap '' INT TERM HUP
  RESUME=
  write_state "$1" "${version:-$(repo_version)}"
  UNDO_DIR=
  trap stopped INT TERM HUP
  [ "$REBUILD" -eq 0 ] || $DOCKER image rm "$PROJECT-app:undo" >>"$LOG_FILE_PATH" 2>&1 || true
}

wait_https() {
  local start
  start=$(date +%s)
  printf 'Waiting for https://%s... ' "$HOST" >&3
  until https_answers; do
    if [ $(($(date +%s) - start)) -ge $((WAIT_SECONDS < 15 ? WAIT_SECONDS : 15)) ]; then
      say "no answer"
      [ "$MUST_ANSWER" -eq 0 ] || die "$EXIT_FAILED" "https://$HOST/healthz does not answer"
      return 0
    fi
    sleep 1
  done
  say "answers"
}

# Runs a command in a process group of its own, where Ctrl-C does not reach it.
apart() { ( set -m; "$@" & wait $! ) </dev/null >>"$LOG_FILE_PATH" 2>&1; }

# Puts back what change_settings saved in UNDO_DIR, and restarts the app and
# nginx with it. Runs at the end of a run that failed or was stopped, or at the
# start of the next one, when this one was killed.
undo_change() {
  trap '' INT TERM HUP PIPE
  local file good=1 DOCKER=${DOCKER/#sudo /sudo -n }   # no question now
  # shellcheck disable=SC2086  # $DOCKER may be "sudo docker"
  if [ -e "$UNDO_DIR/image" ] && apart $DOCKER image inspect "$PROJECT-app:undo"; then
    if apart $DOCKER image tag "$PROJECT-app:undo" "$PROJECT-app"; then apart $DOCKER image rm "$PROJECT-app:undo"; else good=0; fi
  fi
  [ -n "$(state_get UNDO_DIR)" ] || { say "MindRouter runs on as before."; return 0; }
  printf 'Putting the previous settings back... ' >&3
  for file in fullchain.crt server.key; do
    { [ ! -e "$UNDO_DIR/$file" ] && [ ! -L "$UNDO_DIR/$file" ]; } || mv -f "$UNDO_DIR/$file" "$SSL_DIR/$file" || good=0
  done
  # Once only: what somebody writes into .env after that stays.
  if [ ! -e "$UNDO_DIR/put-back" ]; then
    { cp -p "$ENV_FILE" "$UNDO_DIR/env.replaced" && cp -p "$UNDO_DIR/env" "$ENV_FILE.tmp" \
      && mv -f "$ENV_FILE.tmp" "$ENV_FILE" && : >"$UNDO_DIR/put-back"; } || good=0
  fi
  [ ! -e "$UNDO_DIR/restarted" ] || { apart compose up -d --no-deps app && apart compose restart nginx; } || good=0
  [ "$good" -eq 0 ] || state_set UNDO_DIR "" || good=0
  if [ "$good" -eq 1 ]; then
    say "done"
  else
    say "not complete; details in $LOG_FILE_PATH. The next ./install.sh tries it again."
  fi
}

undo_unfinished() {  # at the start of a run
  local dir
  dir=$(state_get UNDO_DIR)
  [ -n "$dir" ] || return 0
  if [ ! -f "$dir/env" ]; then
    warn "the last change of settings stopped halfway, and the previous ones are no longer in $dir: check .env"
    state_set UNDO_DIR ""
    return 0
  fi
  say "The last change of settings stopped before it finished."
  load_state_answers
  UNDO_DIR=$dir
  : >"$dir/restarted"   # the containers may have started again since
  [ -e "$dir/put-back" ] || say "What is in .env now is kept as $dir/env.replaced"
  undo_change || true
  UNDO_DIR=
  trap stopped INT TERM HUP PIPE
}

# --- sign-in providers ---------------------------------------------------------------------

all_set() {  # key...: does .env have a value for each?
  local key
  for key in "$@"; do [ -n "$(env_value "$key")" ] || return 1; done
}

providers_on() {  # as backend/app/settings.py decides it
  ! all_set AZURE_AD_CLIENT_ID AZURE_AD_TENANT_ID || echo entra
  ! all_set GOOGLE_SSO_CLIENT_ID GOOGLE_SSO_CLIENT_SECRET || echo google
  ! all_set OIDC_SSO_ISSUER OIDC_SSO_CLIENT_ID OIDC_SSO_CLIENT_SECRET || echo oidc
  if all_set SAML_SP_ENTITY_ID SAML_IDP_METADATA_URL \
    || all_set SAML_SP_ENTITY_ID SAML_IDP_ENTITY_ID SAML_IDP_SSO_URL SAML_IDP_X509_CERT; then echo saml; fi
}

is_on() { providers_on | has_line -x "$1"; }  # provider

provider_names() {  # of all that are on, in one line
  local provider list=
  for provider in $(providers_on); do list="$list${list:+, }$(provider_name "$provider")"; done
  printf '%s' "$list"
}

provider_name() {
  case "$1" in
    entra) echo "Microsoft Entra" ;;
    google) echo "Google Workspace" ;;
    oidc) echo "OpenID Connect" ;;
    saml) echo "SAML 2.0" ;;
  esac
}

# The address that must be registered at a provider. Before the first install
# has its state, a .env that lies there is not in use.
ENTRA_ADDRESS=   # the one that this run is going to set
redirect_address() {  # provider
  local key path value=
  case "$1" in
    entra) key=AZURE_AD_REDIRECT_URI path=/login/azure/authorized ;;
    google) key=GOOGLE_SSO_REDIRECT_URI path=/login/google/authorized ;;
    oidc) key=OIDC_SSO_REDIRECT_URI path=/login/oidc/authorized ;;
    saml) key=SAML_SP_ACS_URL path=/login/saml/acs ;;
  esac
  [ ! -f "$STATE_FILE" ] || value=$(env_value "$key")
  [ "$1" != entra ] || value=${ENTRA_ADDRESS:-$value}
  value=${value:-$path}
  case "$value" in /*) printf 'https://%s%s' "$HOST" "$value" ;; *) printf '%s' "$value" ;; esac
}

entity_id() {  # the name by which a SAML identity provider knows this MindRouter
  local value=
  [ ! -f "$STATE_FILE" ] || value=$(env_value SAML_SP_ENTITY_ID)
  printf '%s' "${value:-https://$HOST/saml/metadata}"
}

# --- sign-in on a running install ------------------------------------------------------------

NEW_PROVIDER=1   # 0: SSO was on before this run

show_sign_in() {
  local n=0 provider state
  say ""
  say "People can sign in to https://$HOST with a local account and with:"
  for provider in entra google oidc saml; do
    n=$((n + 1)) state=off
    ! is_on "$provider" || state=on
    say "$(printf '  %d  %-19s%s' "$n" "$(provider_name "$provider")" "$state")"
  done
  [ -z "$NOW_DECIDES" ] || say "$(printf '  5  %-19s%s' Groups "$(now_groups)")"
}

# Entra needs the whole address. One that names another host than this install
# is the example's, or from before a change of name.
set_entra_address() {
  local base
  base=$(env_value APP_BASE_URL)
  base=${base:-https://$HOST}
  base=${base%/}
  case "$(lower "$(env_value AZURE_AD_REDIRECT_URI)")" in "$(lower "$base")"/*) ;; *) ENTRA_ADDRESS=$base/login/azure/authorized ;; esac
}

change_provider() {  # asks for the values of SSO, and prepares CHANGES; status 1: later
  local key other
  ! is_on "$SSO" || NEW_PROVIDER=0
  for other in $(providers_on); do
    [ "$NEW_PROVIDER" -eq 1 ] || break
    complain "Who signs in with $(provider_name "$other") today cannot use $(provider_name "$SSO")"$'\n'"with the same email address."
  done
  for key in $(provider_keys "$SSO"); do setv NEW "$key" "$(env_value "$key")"; done
  [ "$SSO" != entra ] || set_entra_address
  if ! q_provider; then
    say "Nothing was changed. When you have it, start ./install.sh again."
    return 1
  fi
  for key in $(provider_keys "$SSO"); do will_set "$key" "$(getv NEW "$key")"; done
  [ -z "$ENTRA_ADDRESS" ] || will_set AZURE_AD_REDIRECT_URI "$ENTRA_ADDRESS"
  [ "$SSO" != saml ] || will_set SAML_SP_ENTITY_ID "$(entity_id)"
}

# Prepares a change of who decides: SAVE_GROUPS. Rules that are there already
# are changed on the page for it, where they can be put in order.
SAVE_GROUPS=0
change_groups() {
  local page="https://$HOST/admin/group-rules"
  if [ -z "$NOW_DECIDES" ] && ! read_groups; then
    interactive || die "$EXIT_FAILED" "cannot read the groups of this install; details: $LOG_FILE_PATH"
    warn "cannot read the groups of this install. Who decides about them can be set here: $page"
    return 0
  fi
  if ! given GROUPS && [ "$NOW_RULES$NOW_PEOPLE" != 00 ]; then
    say ""
    say "Groups: $(now_groups). Change the rules, or who decides, here:"
    [ "$NOW_PEOPLE" -eq 0 ] || say "(people sign in with Entra already, so you can try rules there first)"
    say "  $page"
    return 0
  fi
  DECIDES=$NOW_DECIDES
  q_groups
  [ -z "$RULES" ] && [ "$DECIDES" = "$NOW_DECIDES" ] || SAVE_GROUPS=1
}

confirm_sign_in() {  # the summary and the last question, when anything was typed
  local question="Save the rules? (yes/no)" state="new values"
  [ "$TYPED" -eq 1 ] || return 0
  say ""
  say "Please check. Nothing has been changed yet."
  if [ ${#CHANGES[@]} -gt 0 ]; then
    [ "$NEW_PROVIDER" -eq 0 ] || state="switched on"
    say "     Sign-in         $(provider_name "$SSO"): $state"
    question="Save and restart now? (yes/no)"
  fi
  if [ "$SAVE_GROUPS" -eq 1 ]; then
    say "     Groups          $(decides_title "$DECIDES")"
    plan_rules
  fi
  say ""
  [ ${#CHANGES[@]} -eq 0 ] || say "MindRouter restarts for this. Running requests get a minute to finish, and people
stay signed in."
  drop_typed_ahead
  ask - "$question" yes chk_yes_no
  [ "$ANSWER" = yes ] || { say "Nothing was changed."; exit "$EXIT_REFUSED"; }
}

do_sign_in() {
  local version
  check_sign_in_answers
  load_state_answers
  preflight_basics
  [ "$(health app)" = healthy ] || die "$EXIT_REFUSED" "MindRouter does not run (app: $(health app)). Start it first: docker compose up -d"
  version=$(running_version)
  [ "$version" = "$(repo_version)" ] || die "$EXIT_REFUSED" "MindRouter runs ${version:-an unknown version}, but this checkout is $(repo_version). Finish the update first (deploy/DEPLOYMENT.md, Update Application)."
  if is_on entra; then ENTRA_ON=1; read_groups || true; fi
  if [ "$(lower "$(answer SSO || true)")" = none ]; then
    say "Nothing was changed. This does not switch sign-in off: docs/sso-configuration.md"
    [ "$JSON" -eq 0 ] || summary sso
    return
  fi

  drop_typed_ahead
  CHOICES="entra google oidc saml${NOW_DECIDES:+ groups}"
  if interactive && ! given SSO; then show_sign_in; fi
  ask SSO "Set up or change which one? (1-$(printf '%s' "$CHOICES" | wc -w | tr -d ' '), Enter = nothing)" "" chk_provider
  SSO=$ANSWER
  if [ "$SSO" = groups ]; then SSO=; change_groups
  elif [ -n "$SSO" ]; then
    change_provider || return 0
    if given GROUPS || { [ "$SSO" = entra ] && [ "$NEW_PROVIDER" -eq 1 ] && interactive; }; then change_groups; fi
  elif given GROUPS; then change_groups
  fi
  if [ ${#CHANGES[@]} -eq 0 ] && [ "$SAVE_GROUPS" -eq 0 ]; then
    say "${SSO:+These values are in use already. }Nothing was changed."
    [ "$JSON" -eq 0 ] || summary sso
    return
  fi
  confirm_sign_in
  say ""
  if [ ${#CHANGES[@]} -gt 0 ]; then
    https_answers || MUST_ANSWER=0
    change_settings sso
  fi
  if [ "$SAVE_GROUPS" -eq 1 ]; then
    STOP_TEXT="Look whether the rules for groups were saved: https://$HOST/admin/group-rules"
    save_groups || vfail "the rules were not saved: $WHY. Set them here: https://$HOST/admin/group-rules"
  fi
  verify
  [ -z "$SSO" ] || check_sign_in "$SSO"
  summary sso
}

# --- the menu ---------------------------------------------------------------------------

fetch_releases() {  # without waiting long: this is only for the menu
  local limit=
  ! timeout --foreground 5 true 2>/dev/null || limit="timeout --foreground 30"
  GIT_TERMINAL_PROMPT=0 $limit git -C "$REPO_DIR" fetch --quiet --tags --force origin </dev/null >>"$LOG_FILE_PATH" 2>&1
}

do_menu() {
  local newest='' first="Check that everything works" on
  load_state_answers
  say ""
  say "MindRouter $(state_get INSTALLED_VERSION) is installed here: https://$HOST"
  printf 'Looking for a newer release... ' >&3
  if fetch_releases; then
    newest=$(newest_tag)
    newest=${newest#v}
    [ -n "$newest" ] && ! ver_ge "$(repo_version)" "$newest" || newest=
    say "${newest:-none}"
  else say "could not look"; fi
  [ -z "$newest" ] || first="Upgrade to $newest (both databases are backed up first; MindRouter is away
     for a few minutes)"
  on=$(provider_names)
  say ""
  say "  1  $first"
  say "  2  Sign-in and groups (now: ${on:-local accounts only})"
  say "  3  Hostname, certificate or LibreOffice"
  say "  4  Show what is installed"
  drop_typed_ahead
  CHOICES="upgrade sign-in settings status"
  ask - "Your choice (1-4)" 1 chk_choice
  case "$ANSWER" in
    upgrade) if [ -n "$newest" ]; then do_upgrade; else verify; summary status; fi ;;
    sign-in) do_sign_in ;;
    settings) do_reconfigure ;;
    status) do_status ;;
  esac
}

# --- reconfigure and status -------------------------------------------------------------

# A new hostname: every address in .env that starts with the old one moves.
# SAML_SP_ENTITY_ID stays: it is the name the identity provider knows.
move_addresses() {  # old-hostname
  local old new="https://$HOST" key value list from to
  old=$(env_value APP_BASE_URL)
  old=${old:-https://$1}
  old=${old%/}
  will_set APP_BASE_URL "$new"
  for key in AZURE_AD_REDIRECT_URI GOOGLE_SSO_REDIRECT_URI OIDC_SSO_REDIRECT_URI SAML_SP_ACS_URL; do
    value=$(env_value "$key")
    case "$(lower "$value")/" in "$(lower "$old")"/*) will_set "$key" "$new${value:${#old}}" ;; esac
  done
  list=$(env_get "$ENV_FILE" CORS_ORIGINS || true)   # a list in JSON, which stays without quotes around it
  from="\"$old\"" to="\"$new\""
  [ "${list//$from/}" = "$list" ] || CHANGES+=(CORS_ORIGINS "${list//$from/$to}")
}

do_reconfigure() {
  say_answers_unused
  load_state_answers
  local url version provider note
  url=$(env_value APP_BASE_URL) url=${url#*://} url=${url%%[:/]*}   # the name MindRouter uses now
  ! valid_hostname "$url" || HOST=$url
  local old_host=$HOST old_lo=$LIBREOFFICE
  say "This changes the hostname, the certificate or LibreOffice."
  preflight "$DATA_DIR" "" 0
  https_answers || MUST_ANSWER=0
  if interactive; then
    say ""
    say "Enter keeps what is in [brackets]. Ctrl+C stops."
    drop_typed_ahead
  fi
  q_hostname
  # Somebody gave the name, so one in .env that is none for the public goes.
  [ -z "$url" ] || { ! interactive && ! given HOSTNAME; } || old_host=$url
  q_certificate
  q_libreoffice
  say ""
  [ "$HOST" = "$old_host" ] || move_addresses "$old_host"
  if [ "$LIBREOFFICE" != "$old_lo" ]; then
    REBUILD=1 version=$(running_version)
    [ "${version:-$(repo_version)}" = "$(repo_version)" ] || die "$EXIT_REFUSED" "MindRouter runs $version, but this checkout is $(repo_version). Finish the update first (deploy/DEPLOYMENT.md, Update Application)."
  fi
  will_set INSTALL_LIBREOFFICE "$LIBREOFFICE"
  change_settings reconfigure
  verify
  summary reconfigure
  if [ "$HOST" != "$old_host" ] && [ -n "$(providers_on)" ]; then
    say ""
    say "Nobody can sign in through these until the new address is registered there:"
    for provider in $(providers_on); do
      note=
      [ "$provider" != saml ] || note="  (the entity ID stays $(env_value SAML_SP_ENTITY_ID))"
      say "  $(provider_name "$provider"): $(redirect_address "$provider")$note"
    done
  fi
}

do_status() {
  [ -f "$STATE_FILE" ] || die "$EXIT_USAGE" "MindRouter was not installed with this installer here (no .install-state)"
  load_state_answers
  [ -z "$(state_get UNDO_DIR)" ] || warn "a change of settings did not finish; the next ./install.sh puts the previous ones back"
  local svc states='' version on
  for svc in nginx app mariadb mariadb-archive redis; do states="$states $svc=$(health "$svc")"; done
  version=$(running_version)
  if [ "$JSON" -eq 1 ]; then
    printf '{"installed_version": %s, "running_version": %s, "url": %s, "libreoffice": %s, "certificate": %s, "data_dir": %s, "updated_at": %s, "services": {' \
      "$(json_str "$(state_get INSTALLED_VERSION)")" "$(json_str "${version:-unknown}")" "$(json_str "https://$HOST")" \
      "$([ "$LIBREOFFICE" = true ] && echo true || echo false)" "$(json_str "$CERT_KIND")" "$(json_str "$DATA_DIR")" "$(json_str "$(state_get UPDATED_AT)")"
    local first=1 kv
    for kv in $states; do
      [ $first -eq 1 ] || printf ', '
      printf '%s: %s' "$(json_str "${kv%%=*}")" "$(json_str "${kv#*=}")"
      first=0
    done
    printf '}'
    json_sign_in
    printf '}\n'
    return
  fi
  say "MindRouter at https://$HOST"
  say "  Installed:    $(state_get INSTALLED_VERSION) (last run: $(state_get LAST_RUN), $(state_get UPDATED_AT))"
  say "  Running:      ${version:-not running}"
  say "  LibreOffice:  $([ "$LIBREOFFICE" = true ] && echo included || echo 'not included')"
  on=$(provider_names)
  say "  Sign-in:      ${on:+$on, and }local accounts"
  say "  Certificate:  $CERT_KIND"
  say "  Data:         $DATA_DIR"
  say "  Services:    $states"
}

# --- main -------------------------------------------------------------------------------

show_banner() {
  [ "$NO_BANNER" -eq 0 ] && [ "$JSON" -eq 0 ] && [ -t 1 ] || { say "MindRouter installer $(repo_version)"; return 0; }
  [ -r "$REPO_DIR/deploy/install/banner.sh" ] || { say "MindRouter installer $(repo_version)"; return 0; }
  ( set +eu; MR_VERSION=$(repo_version); . "$REPO_DIR/deploy/install/banner.sh"; mr_banner ) || true
}

main() {
  parse_args "$@"
  # Programs started from here do not need to get the secret answers.
  local name
  for name in $(compgen -v MR_INSTALL_ || true); do
    case "$name" in *_PASSWORD|*_SECRET) export -n "${name?}" ;; esac
  done
  # Checked here because answer() runs in subshells, where stopping ends only
  # those. Not in the middle of an upgrade, which an older release may have
  # started with a file that is gone by now.
  [ -z "$ANSWERS_FILE" ] || [ "$UPGRADE_CONTINUE" -eq 1 ] || { [ -f "$ANSWERS_FILE" ] && [ -r "$ANSWERS_FILE" ]; } \
    || die "$EXIT_USAGE" "cannot read the answers file $ANSWERS_FILE (it must be an ordinary file)"
  cd "$REPO_DIR"
  [ -f "$EXAMPLE_FILE" ] && [ -f "$REPO_DIR/$COMPOSE_NAME" ] || die "$EXIT_USAGE" "run this from a MindRouter checkout"
  if [ "$NONINTERACTIVE" -eq 0 ] && [ ! -t 0 ] && [ "$MODE" != status ] && [ "$UPGRADE_CONTINUE" -eq 0 ]; then
    die "$EXIT_USAGE" "no terminal to ask on; use --non-interactive with --answers (docs/installer.md)"
  fi
  (umask 077 && : >>"$LOG_FILE_PATH")
  log "=== install.sh $(repo_version) $*"
  if [ "$MODE" != status ]; then
    name=$(cat "$REPO_DIR/.install-pid" 2>/dev/null || true)
    if [ -n "$name" ] && [ "$name" != $$ ] && ps -p "$name" -o args= 2>/dev/null | has_line install.sh; then
      die "$EXIT_REFUSED" "another ./install.sh runs here at this moment. Wait for it, or stop it with: kill $name"
    fi
    echo $$ >"$REPO_DIR/.install-pid"
  fi
  # PIPE: from Bash 5.2 on, writing to a closed "| tee" would end this script
  # without at_exit, so nothing would be put back.
  trap stopped INT TERM HUP PIPE
  trap at_exit EXIT
  [ -z "$ANSWERS_FILE" ] || [ "$UPGRADE_CONTINUE" -eq 1 ] || warn_unknown_answers
  command -v docker >/dev/null 2>&1 && pick_docker || true

  if [ "$UPGRADE_CONTINUE" -eq 1 ]; then
    continue_upgrade
  else
    [ "$MODE" = status ] || undo_unfinished
    case "$MODE" in
      status) do_status ;;
      reconfigure)
        [ -f "$STATE_FILE" ] || die "$EXIT_USAGE" "nothing to reconfigure: MindRouter was not installed with this installer here"
        [ -z "$(state_get RESUME)" ] || die "$EXIT_REFUSED" "the last run did not finish; run ./install.sh to carry on with it first"
        show_banner; do_reconfigure ;;
      sso)
        show_banner
        case "$(state_get RESUME)" in
          install) resume_run ;;
          ?*) die "$EXIT_REFUSED" "the last run did not finish; run ./install.sh to carry on with it first" ;;
          *) if [ -f "$STATE_FILE" ]; then do_sign_in
            else
              preflight_basics
              ! detect_existing || die "$EXIT_REFUSED" "this MindRouter was not installed with the installer:$EXISTING_WHY run ./install.sh first, which takes it over"
              do_install
            fi ;;
        esac ;;
      auto)
        show_banner
        if [ -f "$STATE_FILE" ] && [ -n "$(state_get RESUME)" ]; then resume_run
        elif [ -f "$STATE_FILE" ] && [ "$PLAIN" -eq 1 ] && interactive; then do_menu
        elif [ -f "$STATE_FILE" ]; then do_upgrade
        else
          preflight_basics
          if detect_existing; then do_adopt; else do_install; fi
        fi ;;
    esac
  fi
  [ "$VERIFY_FAILED" -eq 0 ] || exit "$EXIT_VERIFY"
}

# Everything above is only definitions, so a checkout that replaces this
# file during an upgrade cannot change what is running.
if [ "${MR_INSTALL_SOURCED:-0}" != 1 ]; then
  main "$@"
  exit 0
fi
