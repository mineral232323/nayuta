#!/usr/bin/env bash
# 学習済み int8 表記 Refiner（2 段目）を GitHub assets リリースへ公開する。
#
#   bash scripts/publish_surface_refiner.sh [onnx] [tag] [unigram_tsv]
#   # 既定: logs/exp_v6_refiner/modernbert_70m_path_frozen_int8.onnx を
#   #       model-surface-refiner-v7-70m へ
#
# 公開ファイル名は `surface_refiner.onnx`（`scripts/android/fetch_assets.sh` が参照する）。
# 第 3 引数の Unigram 語彙（既定 android/app/src/main/assets/model/unigram_vocab.tsv）が
# あれば `unigram_vocab.tsv` として同じリリースへ一緒に上げる。subword 版 Refiner は
# 語彙と組で動くため、片方だけ公開すると CI 側が不整合になる。
# リポジトリは NAYUTA_REFINER_REPO で差し替えられる。
#
# 既定のモデル（ModernBERT-ja 70M Phase C path_frozen nomlpwo int8）の sha256 は
# 0bdacc16566d7920e079ef93c20b883752243f281db7d2edf644ff860bc6cf95、
# 既定の語彙の sha256 は
# 7ab45a751ef2f15ff1aae004b53de86030b037cc481d81b8ff06aae8cf3dcee0。
# `fetch_assets.sh` の既定値と必ず一致させること。
set -euo pipefail
cd "$(dirname "$0")/.."

SRC="${1:-logs/exp_v6_refiner/modernbert_70m_path_frozen_int8.onnx}"
TAG="${2:-model-surface-refiner-v7-70m}"
UNIGRAM="${3:-android/app/src/main/assets/model/unigram_vocab.tsv}"
REPO="${NAYUTA_REFINER_REPO:-Mineral232323/nayuta-assets}"

if [[ ! -f "$SRC" ]]; then
    echo "error: $SRC がありません" >&2
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cp "$SRC" "$tmp/surface_refiner.onnx"
FILES=("$tmp/surface_refiner.onnx")
if [[ -f "$UNIGRAM" ]]; then
    cp "$UNIGRAM" "$tmp/unigram_vocab.tsv"
    FILES+=("$tmp/unigram_vocab.tsv")
else
    echo "warning: $UNIGRAM が無いため unigram_vocab.tsv は公開しません" >&2
fi
echo "== sha256 =="
sha256sum "${FILES[@]}"

if gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
    gh release upload "$TAG" "${FILES[@]}" -R "$REPO" --clobber
else
    gh release create "$TAG" -R "$REPO" \
        --title "Nayuta surface refiner (v7 Phase C ModernBERT-ja-70m)" \
        --notes "2 段目 表記 Refiner（Phase B+C ModernBERT-ja 70M path_frozen nomlpwo int8）と Unigram 語彙。CI の fetch_assets.sh が参照する。" \
        "${FILES[@]}"
fi
echo "published: https://github.com/$REPO/releases/tag/$TAG"
