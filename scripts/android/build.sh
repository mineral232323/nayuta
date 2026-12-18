#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — Android ビルドラッパ
#
# このマシン固有の前提をここに閉じ込める:
#   - JDK は $JAVA_HOME → /usr/lib/jvm/java-21-openjdk → .cache/jdk21 の順
#   - Android SDK はリポジトリ内の .android-sdk
#   - Gradle のキャッシュは $HOME ではなく .cache/gradle（$HOME 側は読み取り専用）
#
# 使い方:
#   bash scripts/android/build.sh                 # assembleDebug
#   bash scripts/android/build.sh clean assembleDebug
#   bash scripts/android/build.sh lintDebug
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ANDROID_DIR="$REPO_ROOT/android"
SDK_DIR="$REPO_ROOT/.android-sdk"

# shellcheck source=scripts/android/env.sh
source "$REPO_ROOT/scripts/android/env.sh"
if ! JAVA_HOME="$(resolve_java_home)"; then
    echo "error: JDK 21 が見つかりません。先に scripts/android/setup_jdk.sh を実行してください。" >&2
    exit 1
fi

if [[ ! -d "$SDK_DIR/platforms/android-35" ]]; then
    echo "error: Android SDK が未導入です。先に scripts/android/setup_sdk.sh を実行してください。" >&2
    exit 1
fi

export JAVA_HOME
export ANDROID_HOME="$SDK_DIR"
export ANDROID_SDK_ROOT="$SDK_DIR"
export GRADLE_USER_HOME="$REPO_ROOT/.cache/gradle"
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p "$GRADLE_USER_HOME"

# ---------------------------------------------------------------------------
# v2 変換バンドル（`.nv2b`）は APK に同梱する辞書そのもの。
#
# Phase 3 以降、変換エンジンは Rust の `nayuta-engine`（`libnayuta_android.so`）と
# `dict/nayuta_v2_p6.nv2b` の 1 組だけになった。旧 v1 の `lexicon.ndict` /
# `bigram.bin` / `scorer.onnx` は使わない。アセットは生成物なので git 管理外で、
# 取得は `scripts/android/fetch_assets.sh`（中身は scripts/desktop/fetch_assets.py）。
# ---------------------------------------------------------------------------
ASSET_DIR="$ANDROID_DIR/app/src/main/assets"
V2_BUNDLE="$ASSET_DIR/dict/nayuta_v2_p6.nv2b"
V2_BUNDLE_FALLBACK="$ASSET_DIR/dict/nayuta.nv2b"
if [[ -f "$V2_BUNDLE" ]]; then
    echo "==> v2 バンドル ($(du -h "$V2_BUNDLE" | cut -f1)) を同梱してビルドします"
elif [[ -f "$V2_BUNDLE_FALLBACK" ]]; then
    echo "==> v2 バンドル ($(du -h "$V2_BUNDLE_FALLBACK" | cut -f1)) を同梱してビルドします"
    echo "    端末側は dict/nayuta.nv2b も読めます（新しい名前は dict/nayuta_v2_p6.nv2b）"
else
    echo "error: $V2_BUNDLE がありません。" >&2
    echo "  取得:" >&2
    echo "    bash scripts/android/fetch_assets.sh" >&2
    exit 1
fi

# ネイティブ層（crates/nayuta-android-jni）が無いと変換・辞書・設定・更新判定が
# すべて動かない。ビルド自体は通るので、警告に留めておく。
if [[ ! -f "$ANDROID_DIR/app/src/main/jniLibs/arm64-v8a/libnayuta_android.so" ]]; then
    echo "warn: jniLibs/arm64-v8a/libnayuta_android.so がありません。" >&2
    echo "      Rust の変換・辞書・設定・更新判定が使えず、かな入力のみの動作になります。" >&2
    echo "      bash scripts/android/build-rust.sh で生成できます。" >&2
fi

if [[ ! -f "$ANDROID_DIR/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so" ]]; then
    echo "warn: jniLibs に libonnxruntime.so がありません。" >&2
    echo "      境界・表記 Refiner の ONNX が読めず、Stage 1 単体の変換になります。" >&2
    echo "      bash scripts/android/build-ort.sh で最小ビルドを作ってください。" >&2
fi

if [[ $# -eq 0 ]]; then
    set -- assembleDebug
fi

cd "$ANDROID_DIR"
./gradlew "$@"
echo
# 実際に生成された APK だけを表示する（assembleRelease でも debug のパスを出していた）
for variant in debug release; do
    apk="$ANDROID_DIR/app/build/outputs/apk/$variant/app-$variant.apk"
    if [[ -f "$apk" ]]; then
        echo "APK: $apk"
    fi
done
