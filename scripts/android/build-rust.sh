#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — Android ネイティブ層（crates/nayuta-android-jni）のビルド
#
# `android/app/src/main/jniLibs/<abi>/libnayuta_android.so` を再生成する。
# `libnayuta_android.so` は `com.nayuta.ime.rust.NayutaRustBridge` の JNI 実装で、
# 変換エンジン（nayuta-engine）・ランタイム・ユーザー辞書・英単語予測・
# アップデート判定コア（nayuta-updater の純粋関数のみ）を 1 本に静的リンクしている。
#
#   bash scripts/android/build-rust.sh                  # arm64-v8a をビルドして配置
#   bash scripts/android/build-rust.sh --check           # ビルドのみ（配置しない）
#   bash scripts/android/build-rust.sh --target x86_64-linux-android
#   bash scripts/android/build-rust.sh --x86_64          # エミュレータ用
#
# 環境変数:
#   NAYUTA_ANDROID_TARGET  Rust ターゲット（既定 aarch64-linux-android）
#   NAYUTA_ANDROID_API     API レベル（既定 26）
#   NAYUTA_NDK_ROOT        NDK のパス（既定はリポジトリ内 .android-sdk/ndk/<最新>）
#   CARGO_TARGET_DIR       ビルド先（既定 <repo>/target）
#
# 前提:
#   - rustup target add aarch64-linux-android（--x86_64 なら x86_64-linux-android）
#   - NDK（build.sh / setup_sdk.sh が .android-sdk に入れる）
#
# `docs/rust-unification.md` §6.2 の `build-decoder.sh` 後継。v2 Stage 1 デコーダは
# この .so に静的リンク済みなので、`scripts/android/build-decoder.sh` は
# このスクリプトを呼ぶだけの互換ラッパになっている。
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDK_DIR="$REPO_ROOT/.android-sdk"
API_LEVEL="${NAYUTA_ANDROID_API:-26}"
TARGET="${NAYUTA_ANDROID_TARGET:-aarch64-linux-android}"
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}"
LIB_NAME="libnayuta_android.so"
CRATE="nayuta-android-jni"

# Rust ターゲット → APK の ABI ディレクトリ名。
abi_for_target() {
    case "$1" in
        aarch64-linux-android) echo "arm64-v8a" ;;
        armv7-linux-androideabi | thumbv7neon-linux-androideabi) echo "armeabi-v7a" ;;
        x86_64-linux-android) echo "x86_64" ;;
        i686-linux-android) echo "x86" ;;
        *) echo "" ;;
    esac
}

CHECK_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) CHECK_ONLY=1 ;;
        --x86_64) TARGET="x86_64-linux-android" ;;
        --arm64 | --aarch64) TARGET="aarch64-linux-android" ;;
        --target)
            if [[ $# -lt 2 ]]; then
                echo "error: --target には Rust ターゲット名が必要です" >&2
                exit 2
            fi
            TARGET="$2"
            shift
            ;;
        --target=*) TARGET="${1#--target=}" ;;
        -h | --help)
            sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "error: 不明な引数: $1" >&2
            exit 2
            ;;
    esac
    shift
done

ABI="$(abi_for_target "$TARGET")"
if [[ -z "$ABI" ]]; then
    echo "error: ABI を判定できない Rust ターゲットです: $TARGET" >&2
    echo "       対応: aarch64-linux-android / armv7-linux-androideabi /" >&2
    echo "             x86_64-linux-android / i686-linux-android" >&2
    exit 2
fi

OUT_SO="$REPO_ROOT/android/app/src/main/jniLibs/$ABI/$LIB_NAME"

if ! rustup target list --installed 2>/dev/null | grep -qx "$TARGET"; then
    echo "error: Rust ターゲット $TARGET が未導入です。" >&2
    echo "       rustup target add $TARGET" >&2
    exit 1
fi

NDK_ROOT="${NAYUTA_NDK_ROOT:-}"
if [[ -z "$NDK_ROOT" || ! -d "$NDK_ROOT" ]]; then
    NDK_ROOT=""
    for candidate in \
        "$SDK_DIR"/ndk/* \
        "${ANDROID_HOME:-$HOME/Android/Sdk}"/ndk/* \
        "${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}"/ndk/*; do
        [[ -d "$candidate" ]] || continue
        NDK_ROOT="$candidate"
    done
fi
if [[ -z "$NDK_ROOT" || ! -d "$NDK_ROOT" ]]; then
    echo "error: NDK が見つかりません（探した場所: $SDK_DIR/ndk/*, \$ANDROID_HOME/ndk/*）。" >&2
    echo "       NAYUTA_NDK_ROOT=/path/to/ndk で指定してください。" >&2
    exit 1
fi

HOST_TAG="linux-x86_64"
if [[ "$(uname -s)" == "Darwin" ]]; then
    HOST_TAG="darwin-x86_64"
fi
TOOLCHAIN="$NDK_ROOT/toolchains/llvm/prebuilt/$HOST_TAG/bin"
LINKER="$TOOLCHAIN/${TARGET}${API_LEVEL}-clang"
if [[ ! -x "$LINKER" ]]; then
    echo "error: リンカがありません: $LINKER" >&2
    echo "       API レベルを変えるなら NAYUTA_ANDROID_API=24 などを指定してください。" >&2
    exit 1
fi

# ワークスペースのプロファイルで上書きされるため、リリース .so のサイズと速度を
# 揃える設定を環境変数で明示する（build-decoder.sh と同じ方針）。
export CARGO_TARGET_DIR="$TARGET_DIR"
export "CARGO_TARGET_$(echo "$TARGET" | tr '[:lower:]-' '[:upper:]_')_LINKER=$LINKER"
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1
export CARGO_PROFILE_RELEASE_STRIP=false

echo "==> ビルド: $CRATE ($TARGET, API $API_LEVEL, ABI $ABI)"
echo "    NDK: $NDK_ROOT"
cd "$REPO_ROOT"
cargo build --release -p "$CRATE" --target "$TARGET"

BUILT_SO="$TARGET_DIR/$TARGET/release/$LIB_NAME"
if [[ ! -f "$BUILT_SO" ]]; then
    echo "error: ビルド成果物がありません: $BUILT_SO" >&2
    exit 1
fi

# JNI エントリポイントが本当に公開されているか（`#[no_mangle]` と名前の綴り間違いは
# .so ができてしまうため、ここで落とす）。
NM="$TOOLCHAIN/llvm-nm"
if [[ -x "$NM" ]]; then
    for symbol in \
        Java_com_nayuta_ime_rust_NayutaRustBridge_nativeCreateRuntime \
        Java_com_nayuta_ime_rust_NayutaRustBridge_nativeProcessActionJson \
        Java_com_nayuta_ime_rust_NayutaRustBridge_nativeEvaluateReleaseUpdateJson; do
        if ! "$NM" -D --defined-only "$BUILT_SO" | grep -q " $symbol\$"; then
            echo "error: JNI シンボルが公開されていません: $symbol" >&2
            exit 1
        fi
    done
    echo "==> JNI エクスポートを確認しました"
fi

if [[ "$CHECK_ONLY" == 1 ]]; then
    echo "==> --check のため配置しません: $BUILT_SO ($(stat -c%s "$BUILT_SO" 2>/dev/null || stat -f%z "$BUILT_SO") bytes)"
    exit 0
fi

mkdir -p "$(dirname "$OUT_SO")"
cp "$BUILT_SO" "$OUT_SO"
STRIP="$TOOLCHAIN/llvm-strip"
if [[ -x "$STRIP" ]]; then
    # JNI のエクスポートは残し、デバッグ情報だけ落とす。
    "$STRIP" --strip-debug "$OUT_SO"
fi

echo "==> 配置しました: $OUT_SO ($(stat -c%s "$OUT_SO" 2>/dev/null || stat -f%z "$OUT_SO") bytes)"
