#!/usr/bin/env bash
# Nayuta 日本語 IME — macOS (InputMethodKit) インストーラ。
#
# 展開した zip の中でこれを実行する (Nayuta.app が隣にある):
#
#   ./install.sh              # ~/Library/Input Methods へ (sudo 不要)
#   ./install.sh --system     # /Library/Input Methods へ (sudo が必要)
#   ./install.sh --prefix DIR # DIR へ
#
# やること:
#   1. 旧 Nayuta / nayuta-daemon / nayuta-settings を停止 (killall)
#   2. Nayuta.app を ditto で差し替え
#   3. xattr -dr com.apple.quarantine で検疫属性を外す (ad-hoc 署名のため Gatekeeper が止める)
#   4. TISRegisterInputSource を Swift ワンライナーで呼び、入力ソース DB へ即時登録
#   5. 「システム設定 → キーボード → 入力ソース」への追加手順を表示
#
# 環境:
#   NAYUTA_SUDO    --system のときに使う sudo コマンド (既定: sudo)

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

[ "$(uname -s)" = "Darwin" ] || die "this installer only runs on macOS"

# ---------------------------------------------------------------------------
# コピー元 / コピー先
# ---------------------------------------------------------------------------
SOURCE_APP=""
if [ -n "$SELF_DIR" ] && [ -d "$SELF_DIR/Nayuta.app" ]; then
  SOURCE_APP="$SELF_DIR/Nayuta.app"
else
  # zip を展開せずにスクリプトだけ実行した場合などの保険。
  for candidate in ./Nayuta.app "$(pwd)/nayuta-macos-arm64/Nayuta.app"; do
    if [ -d "$candidate" ]; then
      SOURCE_APP="$(cd "$candidate" && pwd)"
      break
    fi
  done
fi
[ -n "$SOURCE_APP" ] || die "Nayuta.app not found next to this script; unpack nayuta-macos-arm64.zip first"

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

ROOT_CMD=()
if [ "$(id -u)" -ne 0 ] && [ ! -w "$PREFIX" ] && [ ! -w "$(dirname "$PREFIX")" ]; then
  if command -v "${NAYUTA_SUDO:-sudo}" >/dev/null 2>&1; then
    ROOT_CMD=("${NAYUTA_SUDO:-sudo}")
  else
    die "$PREFIX is not writable by $(id -un); re-run with sudo or pass a writable --prefix"
  fi
fi

run() {
  if [ ${#ROOT_CMD[@]} -gt 0 ]; then
    "${ROOT_CMD[@]}" "$@"
  else
    "$@"
  fi
}

log "installing into $PREFIX"

# ---------------------------------------------------------------------------
# 旧プロセスの停止
# ---------------------------------------------------------------------------
# IMKit はプロセスを掴んだままなので、差し替え前に落とさないと古い実行ファイルが残る。
# 停止できなくても続行する (次のログインで消える)。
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

# ---------------------------------------------------------------------------
# 差し替え
# ---------------------------------------------------------------------------
run mkdir -p "$PREFIX"
if [ -e "$TARGET_APP" ]; then
  log "replacing $TARGET_APP"
  run rm -rf "$TARGET_APP"
fi
# ditto はリソースフォーク・実行権限・シンボリックリンクをそのまま運ぶ。
run ditto "$SOURCE_APP" "$TARGET_APP"

# ブラウザで落とした zip のバイナリには com.apple.quarantine が付く。ad-hoc 署名なので
# Gatekeeper が起動を止めるため、ここで外す (best-effort)。
run xattr -dr com.apple.quarantine "$TARGET_APP" || true

# ---------------------------------------------------------------------------
# 入力ソース DB への登録
# ---------------------------------------------------------------------------
# macOS は /Library/Input Methods 配下を起動時に走査するが、~/Library 側や更新インストールでは
# キャッシュが古いままになることがある。TISRegisterInputSource を直接呼ぶと、ログアウトせずに
# 一覧へ反映される (2 回目以降の更新インストールでは再追加も不要)。
register_input_source() {
  command -v swift >/dev/null 2>&1 || return 0
  local app="$1"
  # Swift の文字列リテラルへ埋め込むので、バックスラッシュと二重引用符だけ逃がす
  # (既定の `~/Library/Input Methods/...` は空白を含む)。
  local literal="${app//\\/\\\\}"
  literal="${literal//\"/\\\"}"
  # swift が無い環境 (Command Line Tools 未導入) では単に入力ソースの登録を諦める。
  swift -e "import Carbon
import Foundation

let status = TISRegisterInputSource(URL(fileURLWithPath: \"$literal\") as CFURL)
FileHandle.standardError.write(\"TISRegisterInputSource -> \\(status)\\n\".data(using: .utf8)!)
" || return 0
}

log "registering the input source"
register_input_source "$TARGET_APP" || warn "TISRegisterInputSource failed; log out and back in once"

cat <<EOF

Nayuta is installed into $TARGET_APP

次の手順で入力を有効にします (初回のみ):
  1. システム設定 → キーボード → テキスト入力「入力ソース」→ 編集…
  2. 左下の「+」→ 日本語 → 「Nayuta」を追加
  3. メニューバーの入力メニュー (あ / A) で Nayuta を選ぶ

一覧に Nayuta が出ない場合:
  - 一度ログアウトして再ログインする (入力ソース DB のキャッシュ更新)
  - それでも出ない場合は次のコマンドで登録し直す:
      swift -e 'import Carbon; import Foundation; TISRegisterInputSource(URL(fileURLWithPath: "$TARGET_APP") as CFURL)'

確認 (変換デーモンが単体で動くか):
  "$TARGET_APP/Contents/MacOS/nayuta-cli" daemon-status

アンインストール:
  ./uninstall.sh$( [ "$SYSTEM" -eq 1 ] && printf ' --system' )
EOF
