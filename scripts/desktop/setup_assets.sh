#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Desktop 用の共通アセットを揃える
#
# `crates/nayuta-engine` は `<repo>/assets/{dict,model}` を直接読む。このスクリプトは
# scripts/desktop/fetch_assets.py を呼び、Linux / Windows のどちらでも同じ 7 ファイルを
# 揃える（取得元と sha256 は fetch_assets.py 側に閉じてある）。
#
# 使い方:
#   bash scripts/desktop/setup_assets.sh
#   bash scripts/desktop/setup_assets.sh --out /tmp/nayuta-assets
#   bash scripts/desktop/setup_assets.sh --skip-refiner --no-local-android
#
# 旧オプションの --symlink / --copy は廃止した（モノレポ統合前の
# `~/products/Nayuta` を指すシンボリックリンクを作るためのもの）。
# 互換のため受け取るが、警告を出して既定の取得動作にそのまま進む。
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$REPO_ROOT/assets"
PYTHON="${PYTHON:-python3}"
FETCH_ARGS=()

usage() {
  cat <<'EOF'
usage: setup_assets.sh [--out DIR] [--skip-refiner] [--no-local-android] [--force]

  --out DIR           出力先（既定: <repo>/assets）
  --skip-refiner      2 段目 表記 Refiner を取得しない
  --no-local-android  android/app/src/main/assets を使わず APK から抜き出す
  --force             配置済みでも再ダウンロードする
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --out)
      OUT_DIR="${2:?--out には出力先ディレクトリを指定してください}"
      shift 2
      ;;
    --out=*)
      OUT_DIR="${1#*=}"
      shift
      ;;
    --symlink|--copy)
      echo "warning: $1 は廃止しました（モノレポ統合でアセットは nayuta-assets から取得します）" >&2
      shift
      ;;
    *)
      FETCH_ARGS+=("$1")
      shift
      ;;
  esac
done

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "error: $PYTHON が見つかりません（Python 3.8 以上が必要です）" >&2
  exit 1
fi

if [[ ${#FETCH_ARGS[@]} -gt 0 ]]; then
  exec "$PYTHON" "$REPO_ROOT/scripts/desktop/fetch_assets.py" --out "$OUT_DIR" "${FETCH_ARGS[@]}"
fi
exec "$PYTHON" "$REPO_ROOT/scripts/desktop/fetch_assets.py" --out "$OUT_DIR"
