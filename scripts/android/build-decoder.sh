#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — v2 Stage 1 ネイティブデコーダ（crates/nayuta-decoder）の Android ビルド
#
# `android/app/src/main/jniLibs/arm64-v8a/libnayuta_decoder.so` はビルド済み
# バイナリを追跡しているので、ソースを変更したらこのスクリプトで作り直して
# コミットする。
#
#   bash scripts/android/build-decoder.sh           # ビルドして jniLibs へ配置
#   bash scripts/android/build-decoder.sh --check    # ビルドのみ（配置しない）
#
# 前提:
#   - rustup target add aarch64-linux-android
#   - リポジトリ内 .android-sdk に NDK が入っている（NAYUTA_NDK_ROOT で上書き可）
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDK_DIR="$REPO_ROOT/.android-sdk"
TARGET="aarch64-linux-android"
API_LEVEL="${NAYUTA_ANDROID_API:-26}"
OUT_SO="$REPO_ROOT/android/app/src/main/jniLibs/arm64-v8a/libnayuta_decoder.so"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"

CHECK_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --check) CHECK_ONLY=1 ;;
        *)
            echo "error: 不明な引数: $arg" >&2
            exit 2
            ;;
    esac
done

if ! rustup target list --installed 2>/dev/null | grep -qx "$TARGET"; then
    echo "error: Rust ターゲット $TARGET が未導入です。" >&2
    echo "       rustup target add $TARGET" >&2
    exit 1
fi

NDK_ROOT="${NAYUTA_NDK_ROOT:-}"
if [[ -z "$NDK_ROOT" ]]; then
    NDK_ROOT="$(ls -d "$SDK_DIR"/ndk/* 2>/dev/null | sort -V | tail -1 || true)"
fi
if [[ -z "$NDK_ROOT" || ! -d "$NDK_ROOT" ]]; then
    echo "error: NDK が見つかりません（探した場所: $SDK_DIR/ndk/*）。" >&2
    echo "       NAYUTA_NDK_ROOT=/path/to/ndk で指定してください。" >&2
    exit 1
fi

TOOLCHAIN="$NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin"
LINKER="$TOOLCHAIN/${TARGET}${API_LEVEL}-clang"
if [[ ! -x "$LINKER" ]]; then
    echo "error: リンカがありません: $LINKER" >&2
    exit 1
fi

# crates/nayuta-decoder はワークスペースに参加しているため、クレート側の
# `[profile.release]`（opt-level 3 / thin LTO / codegen-units 1）はルートの
# プロファイルで上書きされる。同梱する .so の再現性のため、ここで環境変数として与える。
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$LINKER"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1

echo "==> ビルド: nayuta_decoder ($TARGET, API $API_LEVEL)"
echo "    NDK: $NDK_ROOT"
cd "$REPO_ROOT"
cargo build --release -p nayuta_decoder --target "$TARGET"

BUILT_SO="$TARGET_DIR/$TARGET/release/libnayuta_decoder.so"
if [[ ! -f "$BUILT_SO" ]]; then
    echo "error: ビルド成果物がありません: $BUILT_SO" >&2
    exit 1
fi

if [[ "$CHECK_ONLY" == 1 ]]; then
    echo "==> --check のため配置しません: $BUILT_SO"
    exit 0
fi

mkdir -p "$(dirname "$OUT_SO")"
cp "$BUILT_SO" "$OUT_SO"
STRIP="$TOOLCHAIN/llvm-strip"
if [[ -x "$STRIP" ]]; then
    # JNI のエクスポートは残し、デバッグ情報だけ落とす。
    "$STRIP" --strip-debug "$OUT_SO"
fi

echo "==> 配置しました: $OUT_SO ($(stat -c%s "$OUT_SO") bytes)"
