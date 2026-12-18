#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — 学習済みアセットを Android の assets に揃える
#
# 取得元・sha256 の固定値・軽量化はすべて scripts/desktop/fetch_assets.py が持つ。
# ここは出力先を android/app/src/main/assets に切り替えるだけの薄いラッパーで、
# sha256 を二重管理しない（AGENTS.md / docs/rust-unification.md §6.1）。
#
# 揃うもの（v2 Hybrid 共通アセット）:
#   dict/nayuta_v2_p6.nv2b         … Stage 1 の辞書バンドル（軽量化して配置）
#   dict/english.tsv               … ローカルの android assets があればコピー、
#                                    無ければベースリリース APK から抽出
#   model/boundary_katakana.onnx   … 文字境界 / カタカナ予測
#   model/surface_refiner.onnx     … 2 段目 表記 Refiner（任意・NAYUTA_SURFACE_REFINER=0 で省略）
#   model/unigram_vocab.tsv        … Refiner の語彙（ONNX と組で使う）
#
# 旧 v1 アセット（lexicon.ndict / bigram.bin / scorer.onnx / vocab.txt /
# surface_reranker.onnx）と .gz の重複が残っていれば fetch_assets.py が削除する。
#
#   NAYUTA_RELEASE_TAG が設定されていれば、english.tsv を取り出すベース APK の
#   タグとして NAYUTA_BASE_APK_TAG に引き継ぐ（CI の setup-env が前回タグを渡す）。
#
# 使い方:
#   bash scripts/android/fetch_assets.sh
#   NAYUTA_RELEASE_TAG=v0.2.4-pre bash scripts/android/fetch_assets.sh
#   NAYUTA_V2_TAG=v2-p6-tier3-mid-r018 bash scripts/android/fetch_assets.sh
#   NAYUTA_SLIM_ASSETS=0 bash scripts/android/fetch_assets.sh   # 軽量化を省略
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASSET_DIR="$REPO_ROOT/android/app/src/main/assets"

# 旧名（リリースタグ）でもベース APK のタグを指定できるようにする。
if [[ -n "${NAYUTA_RELEASE_TAG:-}" && -z "${NAYUTA_BASE_APK_TAG:-}" ]]; then
    export NAYUTA_BASE_APK_TAG="$NAYUTA_RELEASE_TAG"
fi

mkdir -p "$ASSET_DIR"
python3 "$REPO_ROOT/scripts/desktop/fetch_assets.py" --out "$ASSET_DIR" "$@"

echo "==> 展開しました: $ASSET_DIR"
find "$ASSET_DIR/dict" "$ASSET_DIR/model" -type f -printf '    %P\t%s bytes\n' 2>/dev/null | sort || true
