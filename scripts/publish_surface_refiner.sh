#!/usr/bin/env bash
# 学習済み int8 表記 Refiner（2 段目・Phase 2）を GitHub assets リリースへ公開する。
#
#   bash scripts/publish_surface_refiner.sh [onnx] [tag]
#   # 既定: logs/refiner_v1/refiner_pretrained-2l_int8.onnx を model-surface-refiner-v1-2l へ
#
# 公開ファイル名は `surface_refiner.onnx`（`scripts/android/fetch_assets.sh` が参照する）。
# リポジトリは NAYUTA_REFINER_REPO で差し替えられる。
#
# 既定のモデル（pretrained-2l int8 / 26.11MB / B=1 1 パス）の sha256 は
# 754f1049d354ad76736348c281ed5923bf0325108a8479a78365f7768f62e241。
# `fetch_assets.sh` の既定値と必ず一致させること。
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:-logs/refiner_v1/refiner_pretrained-2l_int8.onnx}"
TAG="${2:-model-surface-refiner-v1-2l}"
REPO="${NAYUTA_REFINER_REPO:-Mineral232323/nayuta-assets}"

if [[ ! -f "$SRC" ]]; then
    echo "error: $SRC がありません" >&2
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cp "$SRC" "$tmp/surface_refiner.onnx"
echo "== sha256 =="
sha256sum "$tmp/surface_refiner.onnx"

if gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
    gh release upload "$TAG" "$tmp/surface_refiner.onnx" -R "$REPO" --clobber
else
    gh release create "$TAG" -R "$REPO" \
        --title "Nayuta surface refiner" \
        --notes "2 段目 表記 Refiner（Phase 2 pretrained-2l [0,1] int8, 26.11MB, B=1 1 パス）。CI の fetch_assets.sh が参照する。" \
        "$tmp/surface_refiner.onnx"
fi
echo "published: https://github.com/$REPO/releases/tag/$TAG"
