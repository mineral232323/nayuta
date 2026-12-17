#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — 使う op だけ入れた ONNX Runtime をビルドする（arm64-v8a）
#
# 既定の `onnxruntime-android` AAR は画像・音声・学習系まで含む全 op 版で、
# arm64 の `libonnxruntime.so` が約 34 MB ある。Nayuta が実際に使うのは
# `assets/model` の ONNX 2 本に現れる 42 op だけなので、その設定で
# op 削減ビルド（`--include_ops_by_config`、`.onnx` 形式対応）にすると約 11.6 MB になる（-22.6 MB）。
#
#   bash scripts/android/build-ort.sh                 # ビルドして jniLibs へコピー
#   bash scripts/android/build-ort.sh --no-copy       # ビルドだけ
#
# 前提: cmake / ninja / protoc、NDK（.android-sdk/ndk）、python3（*.venv* 優先）。
# ONNX Runtime のソースは .cache/ort/onnxruntime に clone する（初回のみ）。
#
# 生成物は `android/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so` で、
# `libnayuta_android.so` と同じく追跡対象（ビルド済み .so をコミットする方針）。
#
# Phase 3 以降、ONNX Runtime は Java 版 AAR ではなく Rust の `ort` クレートが
# `ort::init_from(<nativeLibraryDir>/libonnxruntime.so)` で直接ロードする。
# Java の JNI ラッパ（`libonnxruntime4j_jni.so`）を同梱しないため、その
# 未定義シンボルを埋めるための `--use_nnapi` も付けない
# （docs/rust-unification.md §5.1 / §6.2）。
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORT_VERSION="${NAYUTA_ORT_VERSION:-1.31.1}"
CACHE_DIR="$REPO_ROOT/.cache/ort"
ORT_SRC="$CACHE_DIR/onnxruntime"
BUILD_DIR="$CACHE_DIR/ort-build"
NDK_DIR="$REPO_ROOT/.android-sdk/ndk"
OUT_SO="$BUILD_DIR/MinSizeRel/libonnxruntime.so"
DEST_SO="$REPO_ROOT/android/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so"
MODEL_DIR="$REPO_ROOT/android/app/src/main/assets/model"

copy=1
for arg in "$@"; do
    case "$arg" in
    --no-copy) copy=0 ;;
    *)
        echo "error: 不明な引数 $arg" >&2
        exit 2
        ;;
    esac
done

ndk="$(ls -d "$NDK_DIR"/* 2>/dev/null | sort -V | tail -1)"
if [[ -z "$ndk" ]]; then
    echo "error: NDK が見つかりません（$NDK_DIR）" >&2
    exit 1
fi
if [[ ! -d "$MODEL_DIR" ]]; then
    echo "error: $MODEL_DIR がありません。先に scripts/android/fetch_assets.sh。" >&2
    exit 1
fi

# 使う op の一覧は同梱する ONNX から機械的に作る（op を足したら作り直す）。
PY="$REPO_ROOT/.venv/bin/python"
[[ -x "$PY" ]] || PY=python3
if [[ ! -d "$ORT_SRC" ]]; then
    echo "==> onnxruntime $ORT_VERSION を clone します"
    mkdir -p "$CACHE_DIR"
    git clone --depth 1 --branch "v$ORT_VERSION" --recursive \
        https://github.com/microsoft/onnxruntime "$ORT_SRC"
fi
OP_CONFIG="$CACHE_DIR/ops-$ORT_VERSION.config"
"$PY" "$ORT_SRC/tools/python/create_reduced_build_config.py" -f ONNX "$MODEL_DIR" "$OP_CONFIG"

# Java ラッパを含めないので NNAPI 実行プロバイダは要らない。
# 同梱モデルは通常の `.onnx` 形式のため `--minimal_build` は付けず、
# `--include_ops_by_config` で使用する 42 op だけを残してサイズを絞る。
rm -rf "$BUILD_DIR"
cd "$ORT_SRC"
"$PY" tools/ci_build/build.py \
    --build_dir "$BUILD_DIR" \
    --config MinSizeRel \
    --android --android_abi arm64-v8a --android_api 26 \
    --android_sdk_path "$REPO_ROOT/.android-sdk" \
    --android_ndk_path "$ndk" \
    --include_ops_by_config "$OP_CONFIG" \
    --disable_contrib_ops --disable_ml_ops \
    --cmake_extra_defines onnxruntime_BUILD_UNIT_TESTS=OFF \
    --target onnxruntime \
    --skip_tests --build_shared_lib \
    --parallel "$(nproc)" \
    --update --build

if [[ ! -f "$OUT_SO" ]]; then
    echo "error: $OUT_SO が生成されていません" >&2
    exit 1
fi
echo "==> ビルド結果: $(stat -c %s "$OUT_SO" 2>/dev/null || stat -f %z "$OUT_SO") bytes"

if [[ $copy -eq 1 ]]; then
    mkdir -p "$(dirname "$DEST_SO")"
    cp "$OUT_SO" "$DEST_SO"
    echo "==> $DEST_SO へコピーしました"
fi
