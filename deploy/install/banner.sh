#!/usr/bin/env bash
# The banner install.sh shows when it starts (it sources this file).
#
#   bash deploy/install/banner.sh            animated in a color terminal
#   bash deploy/install/banner.sh --static   the logo the installer prints
#                                            when it cannot animate
#
# Animates only when stdout is a terminal at least 60 columns wide, TERM is
# not "dumb", NO_COLOR is unset and MR_INSTALL_NO_ANIMATION is not 1.
# Uses block letters in a UTF-8 terminal and plain ASCII otherwise.
# Works in bash 3.2 (macOS) and later.

MR_VERSION="${MR_VERSION:-}"
MR_TAGLINE="LLM inference gateway: one front door, fair-share routing to your GPUs"

mr__esc=$'\033'

mr__load() {  # name: read lines from stdin into the named array
  local _line _i=0
  eval "$1=()"
  while IFS= read -r _line; do
    eval "$1[$_i]=\"\$_line\""
    _i=$((_i + 1))
  done
}

mr__load MR_LOGO_BLOCK <<'EOF'
          ███╗   ███╗██╗███╗   ██╗██████╗
          ████╗ ████║██║████╗  ██║██╔══██╗
          ██╔████╔██║██║██╔██╗ ██║██║  ██║
          ██║╚██╔╝██║██║██║╚██╗██║██║  ██║
          ██║ ╚═╝ ██║██║██║ ╚████║██████╔╝
          ╚═╝     ╚═╝╚═╝╚═╝  ╚═══╝╚═════╝
██████╗  ██████╗ ██╗   ██╗████████╗███████╗██████╗
██╔══██╗██╔═══██╗██║   ██║╚══██╔══╝██╔════╝██╔══██╗
██████╔╝██║   ██║██║   ██║   ██║   █████╗  ██████╔╝
██╔══██╗██║   ██║██║   ██║   ██║   ██╔══╝  ██╔══██╗
██║  ██║╚██████╔╝╚██████╔╝   ██║   ███████╗██║  ██║
╚═╝  ╚═╝ ╚═════╝  ╚═════╝    ╚═╝   ╚══════╝╚═╝  ╚═╝
EOF

mr__load MR_LOGO_ASCII <<'EOF'
 __  __ _           _ ____             _
|  \/  (_)_ __   __| |  _ \ ___  _   _| |_ ___ _ __
| |\/| | | '_ \ / _` | |_) / _ \| | | | __/ _ \ '__|
| |  | | | | | | (_| |  _ < (_) | |_| | ||  __/ |
|_|  |_|_|_| |_|\__,_|_| \_\___/ \__,_|\__\___|_|
EOF

mr__utf8() {
  case "$(locale charmap 2>/dev/null)" in UTF-8|utf8) return 0 ;; esac
  return 1
}

mr__can_animate() {
  [ -t 1 ] || return 1
  [ -z "${NO_COLOR:-}" ] || return 1
  [ "${MR_INSTALL_NO_ANIMATION:-0}" != 1 ] || return 1
  case "${TERM:-dumb}" in dumb|"") return 1 ;; esac
  [ "$(tput cols 2>/dev/null || echo 80)" -ge 60 ] || return 1
  return 0
}

mr__colors() {  # set the palette for this terminal
  local n
  n=$(tput colors 2>/dev/null || echo 8)
  MR_RESET="${mr__esc}[0m"
  if [ "$n" -ge 256 ]; then
    # cyan through periwinkle to violet and pink, one color per logo row
    local codes="87 81 75 69 63 99 135 171 207 206 205 204" c i=0
    for c in $codes; do MR_ROW[i]="${mr__esc}[38;5;${c}m"; i=$((i + 1)); done
    MR_EDGE="${mr__esc}[1;38;5;231m"
    MR_DIM="${mr__esc}[38;5;242m"
    MR_TEXT="${mr__esc}[38;5;252m"
    MR_ROUTER="${mr__esc}[1;38;5;81m"
    MR_HOT="${mr__esc}[1;38;5;16;48;5;220m"
    MR_PKT="${mr__esc}[1;38;5;220m"
    MR_LIT="${mr__esc}[1;38;5;84m"
  else
    local i
    for i in 0 1 2 3 4 5; do MR_ROW[i]="${mr__esc}[36m"; done
    for i in 6 7 8 9 10 11; do MR_ROW[i]="${mr__esc}[35m"; done
    MR_EDGE="${mr__esc}[1;37m"
    MR_DIM="${mr__esc}[2m"
    MR_TEXT="${mr__esc}[0m"
    MR_ROUTER="${mr__esc}[1;36m"
    MR_HOT="${mr__esc}[1;30;43m"
    MR_PKT="${mr__esc}[1;33m"
    MR_LIT="${mr__esc}[1;32m"
  fi
}

mr__restore() { printf '%s' "${mr__esc}[0m${mr__esc}[?25h"; }

# --- the logo, revealed left to right with a bright leading edge ------------

mr__logo_frame() {  # reveal column (-1 = finished)
  local c=$1 i row
  for ((i = 0; i < ${#MR_LOGO_BLOCK[@]}; i++)); do
    row="${MR_LOGO_BLOCK[$i]}"
    if [ "$c" -lt 0 ]; then
      printf '  %s%s%s%s\n' "${MR_ROW[$i]}" "$row" "$MR_RESET" "${mr__esc}[K"
    else
      printf '  %s%s%s%s%s%s\n' "${MR_ROW[$i]}" "${row:0:c}" \
        "$MR_EDGE" "${row:c:2}" "$MR_RESET" "${mr__esc}[K"
    fi
  done
}

mr__animate_logo() {
  local height=${#MR_LOGO_BLOCK[@]} width=0 i c
  for ((i = 0; i < height; i++)); do
    [ ${#MR_LOGO_BLOCK[$i]} -gt "$width" ] && width=${#MR_LOGO_BLOCK[$i]}
  done
  for ((c = 0; c <= width; c += 2)); do
    mr__logo_frame "$c"
    printf '%s' "${mr__esc}[${height}A"
    sleep 0.015
  done
  mr__logo_frame -1
}

mr__type() {  # text color: type it out
  local s="$1" i
  printf '  %s' "$2"
  for ((i = 0; i < ${#s}; i++)); do
    printf '%s' "${s:i:1}"
    sleep 0.006
  done
  printf '%s\n' "$MR_RESET"
}

# --- requests flowing through MindRouter to three GPUs ----------------------

# shellcheck disable=SC2034  # MR_D0..2 are read through eval in mr__diagram_frame
mr__diagram() {
  if mr__utf8; then
    MR_D0="                                    ┌──▶ [ gpu-a ]"
    MR_D1="  apps ━━━━━━━━━━━━▶ (MindRouter) ━━┼──▶ [ gpu-b ]"
    MR_D2="                                    └──▶ [ gpu-c ]"
    MR_DOT="●"
  else
    MR_D0="                                    +--> [ gpu-a ]"
    MR_D1="  apps ============> (MindRouter) ==+--> [ gpu-b ]"
    MR_D2="                                    +--> [ gpu-c ]"
    MR_DOT="o"
  fi
}

mr__seg() {  # text color dot_index (-1 for none)
  local t="$1" col="$2" p=$3
  if [ "$p" -lt 0 ]; then
    printf '%s%s' "$col" "$t"
  else
    printf '%s%s%s%s%s%s' "$col" "${t:0:p}" "$MR_PKT" "$MR_DOT" "$col" "${t:p+1}"
  fi
}

mr__diagram_frame() {  # dot_row dot_col router_hot lit_a lit_b lit_c
  local dr=$1 dc=$2 hot=$3 r line left mid right box p lit
  for r in 0 1 2; do
    eval "line=\"\$MR_D$r\""
    left="${line:0:21}" mid="${line:21:12}" right="${line:33:8}" box="${line:41}"
    printf '%s' "${mr__esc}[K"
    p=-1; [ "$dr" -eq "$r" ] && [ "$dc" -lt 21 ] && p=$dc
    mr__seg "$left" "$MR_DIM" "$p"
    if [ "$r" -eq 1 ]; then
      if [ "$hot" -eq 1 ]; then printf '%s%s%s' "$MR_HOT" "$mid" "$MR_RESET"
      else printf '%s%s%s' "$MR_ROUTER" "$mid" "$MR_RESET"; fi
    else
      printf '%s' "$mid"
    fi
    p=-1; [ "$dr" -eq "$r" ] && [ "$dc" -ge 33 ] && p=$((dc - 33))
    mr__seg "$right" "$MR_DIM" "$p"
    eval "lit=\${$((r + 4))}"
    if [ "$lit" -eq 1 ]; then printf '%s%s' "$MR_LIT" "$box"
    else printf '%s%s' "$MR_DIM" "$box"; fi
    printf '%s\n' "$MR_RESET"
  done
}

mr__animate_routing() {
  local la=0 lb=0 lc=0 t c _
  mr__diagram
  for t in 0 1 2; do
    for ((c = 7; c <= 18; c++)); do      # into MindRouter
      mr__diagram_frame 1 "$c" 0 $la $lb $lc; printf '%s' "${mr__esc}[3A"; sleep 0.018
    done
    for _ in 1 2 3; do                    # routing decision
      mr__diagram_frame -1 0 1 $la $lb $lc; printf '%s' "${mr__esc}[3A"; sleep 0.04
    done
    for c in 34 35 36; do                 # out to the junction
      mr__diagram_frame 1 "$c" 0 $la $lb $lc; printf '%s' "${mr__esc}[3A"; sleep 0.018
    done
    for c in 37 38 39; do                 # and on to the chosen GPU
      mr__diagram_frame "$t" "$c" 0 $la $lb $lc; printf '%s' "${mr__esc}[3A"; sleep 0.018
    done
    case $t in 0) la=1 ;; 1) lb=1 ;; 2) lc=1 ;; esac
  done
  mr__diagram_frame -1 0 0 $la $lb $lc
}

# --- entry points -------------------------------------------------------------

mr_banner_static() {
  local i cols
  cols=$(tput cols 2>/dev/null || echo 80)
  echo
  if mr__utf8 && [ "$cols" -ge 56 ]; then
    for ((i = 0; i < ${#MR_LOGO_BLOCK[@]}; i++)); do printf '  %s\n' "${MR_LOGO_BLOCK[$i]}"; done
  elif [ "$cols" -ge 56 ]; then
    for ((i = 0; i < ${#MR_LOGO_ASCII[@]}; i++)); do printf '  %s\n' "${MR_LOGO_ASCII[$i]}"; done
  else
    echo "  MindRouter"
  fi
  echo
  echo "  $MR_TAGLINE"
  [ -z "$MR_VERSION" ] || echo "  installer $MR_VERSION"
  echo
}

mr_banner() {
  if ! mr__can_animate || [ "${1:-}" = "--static" ]; then
    mr_banner_static
    return
  fi
  if ! mr__utf8; then  # animate the ASCII logo the same way
    MR_LOGO_BLOCK=("${MR_LOGO_ASCII[@]}")
  fi
  mr__colors
  trap 'mr__restore; echo; exit 130' INT TERM
  printf '%s\n' "${mr__esc}[?25l"
  mr__animate_logo
  echo
  mr__type "$MR_TAGLINE" "$MR_TEXT"
  [ -z "$MR_VERSION" ] || mr__type "installer $MR_VERSION" "$MR_DIM"
  echo
  mr__animate_routing
  echo
  mr__restore
  trap - INT TERM
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  mr_banner "$@"
fi
