#!/usr/bin/env bash
# Nayuta 日本語 IME — macOS (InputMethodKit) アンインストーラ。
#
#   ./uninstall.sh              # ~/Library/Input Methods/Nayuta.app を削除
#   ./uninstall.sh --system     # /Library/Input Methods/Nayuta.app を削除 (sudo が必要)
#   ./uninstall.sh --prefix DIR # DIR/Nayuta.app を削除
#
# 実行中の Nayuta / nayuta-daemon / nayuta-settings を停止してから Nayuta.app を消す。
# 学習データと設定 (~/Library/Application Support/nayuta) は**残す** — 再インストールすると
# そのまま使える。消したい場合は下の案内に従って手動で削除する。

set -euo pipefail

SELF="${BASH_SOURCE[0]:-}"
SELF_DIR=""
if [ -n "$SELF" ] && [ -f "$SELF" ]; then
  SELF_DIR="$(cd "$(dirname "$SELF")" && pwd)"
fi

SYSTEM=0
PREFIX=""

usage() {
  sed -n '2,/^set -euo pipefail$/p' "${BASH_SOURCE[0]:-$0}" | sed '$d' | sed 's/^# \{0,1\}//'
}

log() { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
die() {
  printf '\033[31merror:\033[0m %s\n' "$*" >&2
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
  --system) SYSTEM=1 ;;
  --prefix)
    shift
    [ $# -gt 0 ] || die "--prefix needs a directory"
    PREFIX="$1"
    ;;
  --prefix=*) PREFIX="${1#--prefix=}" ;;
  -h | --help)
    usage
    exit 0
    ;;
  *) die "unknown option: $1 (see --help)" ;;
  esac
  shift
done

[ "$(uname -s)" = "Darwin" ] || die "this uninstaller only runs on macOS"

if [ -z "$PREFIX" ]; then
  if [ "$SYSTEM" -eq 1 ]; then
    PREFIX="/Library/Input Methods"
  else
    PREFIX="$HOME/Library/Input Methods"
  fi
fi
PREFIX="${PREFIX%/}"
case "$PREFIX" in
/*) ;;
*) die "prefix must be an absolute path: $PREFIX" ;;
esac
TARGET_APP="$PREFIX/Nayuta.app"

if [ ! -e "$TARGET_APP" ]; then
  warn "no installation at $TARGET_APP"
  warn "check the other location too: $HOME/Library/Input Methods / /Library/Input Methods"
  exit 1
fi

ROOT_CMD=()
if [ "$(id -u)" -ne 0 ] && [ ! -w "$PREFIX" ]; then
  if command -v "${NAYUTA_SUDO:-sudo}" >/dev/null 2>&1; then
    ROOT_CMD=("${NAYUTA_SUDO:-sudo}")
  else
    die "$PREFIX is not writable by $(id -un); re-run with sudo"
  fi
fi

run() {
  if [ ${#ROOT_CMD[@]} -gt 0 ]; then
    "${ROOT_CMD[@]}" "$@"
  else
    "$@"
  fi
}

# IMKit とデーモンは削除する前に落とす。掴んだままだとファイルが消えても動き続ける。
for proc in Nayuta nayuta-daemon nayuta-settings; do
  if pgrep -x "$proc" >/dev/null 2>&1; then
    log "stopping $proc"
    killall -q "$proc" 2>/dev/null || true
  fi
done
for _ in $(seq 1 30); do
  pgrep -x nayuta-daemon >/dev/null 2>&1 || break
  sleep 0.1
done

log "removing $TARGET_APP"
run rm -rf "$TARGET_APP"

cat <<EOF

Nayuta was removed from $PREFIX

そのまま残しているもの (再インストールすると再利用されます):
  ~/Library/Application Support/nayuta/   学習データ・ユーザー辞書・設定
  ~/Library/Logs/Nayuta/                  imkit.log

完全に消す場合:
  rm -rf ~/Library/Application\\ Support/nayuta ~/Library/Logs/Nayuta

メニューバーや入力ソース一覧に Nayuta が残っている場合は、次のいずれかで消えます:
  - システム設定 → キーボード → 入力ソースから Nayuta を「−」で削除
  - 一度ログアウトして再ログイン (入力ソース DB のキャッシュ更新)
EOF
