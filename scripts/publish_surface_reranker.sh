#!/usr/bin/env bash
# 学習済み int8 表記文リランカー（2 段目）を GitHub assets リリースへ公開する。
#
#   bash scripts/publish_surface_reranker.sh [onnx] [tag]
#   # 既定: logs/surface_v2/surface_reranker_pretrained-1l.onnx を model-surface-v2-1l へ
#
# 公開ファイル名は `surface_reranker.onnx`（`scripts/android/fetch_assets.sh` が参照する）。
# リポジトリは NAYUTA_SURFACE_REPO で差し替えられる。
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:-logs/surface_v2/surface_reranker_pretrained-1l.onnx}"
TAG="${2:-model-surface-v2-1l}"
REPO="${NAYUTA_SURFACE_REPO:-Mineral232323/nayuta-assets}"

if [[ ! -f "$SRC" ]]; then
    echo "error: $SRC がありません" >&2
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cp "$SRC" "$tmp/surface_reranker.onnx"
echo "== sha256 =="
sha256sum "$tmp/surface_reranker.onnx"

if gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
    gh release upload "$TAG" "$tmp/surface_reranker.onnx" -R "$REPO" --clobber
else
    gh release create "$TAG" -R "$REPO" \
        --title "Nayuta surface reranker" \
        --notes "2 段目 表記文リランカー（pretrained-1l int8, 14.78MB）。CI の fetch_assets.sh が参照する。" \
        "$tmp/surface_reranker.onnx"
fi
echo "published: https://github.com/$REPO/releases/tag/$TAG"
