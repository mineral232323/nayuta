#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — 旧 `build-decoder.sh` の互換ラッパ
#
# Phase 3 で v2 Stage 1 デコーダ（`libnayuta_decoder.so`）は
# `crates/nayuta-android-jni`（`libnayuta_android.so`）へ統合された。以降の
# ネイティブ層は `scripts/android/build-rust.sh` が唯一のビルド経路なので、
# このスクリプトは引数をそのまま渡すだけの互換エイリアスとして残す
# （docs/rust-unification.md §6.2）。
#
#   bash scripts/android/build-decoder.sh            # build-rust.sh と同じ
#   bash scripts/android/build-decoder.sh --check    # ビルドのみ（配置しない）
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "==> build-decoder.sh は build-rust.sh の互換ラッパです（libnayuta_android.so をビルドします）"
exec bash "$REPO_ROOT/scripts/android/build-rust.sh" "$@"
