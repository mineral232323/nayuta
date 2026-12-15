#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — ONNX Runtime の Android AAR から arm64-v8a の本体 .so を抜く
#
# `onnxruntime-android` の AAR は全 op 入りの `libonnxruntime.so`（約 34 MB）を
# 同梱している。Nayuta が使う op は 42 個だけなので、リポジトリ側で
# `jniLibs/arm64-v8a/libonnxruntime.so`（約 6.6 MB）を用意し、AAR からは
# 同じ名前の .so を取り除いて衝突を避ける。
#
# * `libonnxruntime4j_jni.so`（Java バインディングの薄い層）と `classes.jar`
#   は AAR のものをそのまま使う（差し替えると JNI のシグネチャが合わなくなる）。
# * x86 系の .so は APK に入らない（`abiFilters`）ので触らない。
#
# 使い方:
#   bash scripts/android/prepare_ort_aar.sh          # 生成（キャッシュがあれば再利用）
#   bash scripts/android/prepare_ort_aar.sh --force  # 作り直す
#
# 差し替える .so の作り直しは scripts/android/build-ort.sh。
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ORT_VERSION="${NAYUTA_ORT_VERSION:-1.31.1}"
CACHE_DIR="$REPO_ROOT/.cache/ort"
LIBS_DIR="$REPO_ROOT/android/app/libs"
OUT_AAR="$LIBS_DIR/onnxruntime-android-slim.aar"
STAMP="$LIBS_DIR/.onnxruntime-slim-$ORT_VERSION"
SRC_AAR="$CACHE_DIR/onnxruntime-android-$ORT_VERSION.aar"
SRC_PATH="com/microsoft/onnxruntime/onnxruntime-android/$ORT_VERSION/onnxruntime-android-$ORT_VERSION.aar"
# repo1.maven.org は GitHub ランナーから 404 を返すことがある（Robolectric の
# 取得で実際に踏んでいる）ので、到達できるミラーを順に試す。
SRC_MIRRORS=(
    "https://maven-central.storage-download.googleapis.com/maven2"
    "https://repo1.maven.org/maven2"
    "https://repo.maven.apache.org/maven2"
)
CUSTOM_SO="$REPO_ROOT/android/app/src/main/jniLibs/arm64-v8a/libonnxruntime.so"

force=0
for arg in "$@"; do
    case "$arg" in
    --force) force=1 ;;
    *)
        echo "error: 不明な引数 $arg" >&2
        exit 2
        ;;
    esac
done

if [[ $force -eq 0 && -f "$OUT_AAR" && -f "$STAMP" ]]; then
    exit 0
fi

if [[ ! -f "$CUSTOM_SO" ]]; then
    echo "error: $CUSTOM_SO がありません。" >&2
    echo "  scripts/android/build-ort.sh でビルドするか、リポジトリの追跡ファイルを戻してください。" >&2
    exit 1
fi

mkdir -p "$CACHE_DIR" "$LIBS_DIR"
if [[ ! -f "$SRC_AAR" ]]; then
    echo "==> onnxruntime-android $ORT_VERSION の AAR を取得します"
    for base in "${SRC_MIRRORS[@]}"; do
        if curl -fsSL --retry 2 --retry-delay 3 --retry-all-errors --max-time 300 \
            -o "$SRC_AAR.tmp" "$base/$SRC_PATH"; then
            mv "$SRC_AAR.tmp" "$SRC_AAR"
            break
        fi
        rm -f "$SRC_AAR.tmp"
        echo "warn: 取得できませんでした: $base" >&2
    done
    if [[ ! -f "$SRC_AAR" ]]; then
        echo "error: onnxruntime-android $ORT_VERSION の AAR を取得できませんでした" >&2
        exit 1
    fi
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
(
    cd "$work"
    unzip -q "$SRC_AAR"
    rm -f jni/arm64-v8a/libonnxruntime.so
    rm -f "$OUT_AAR.tmp"
    # `jar` が無い環境でも動くよう zip で詰め直す（AAR はただの zip）。
    zip -q -r -X "$OUT_AAR.tmp" .
)
mv "$OUT_AAR.tmp" "$OUT_AAR"
printf '%s\n' "$ORT_VERSION" >"$STAMP"

before=$(stat -c %s "$SRC_AAR" 2>/dev/null || stat -f %z "$SRC_AAR")
after=$(stat -c %s "$OUT_AAR" 2>/dev/null || stat -f %z "$OUT_AAR")
echo "==> onnxruntime-android-slim.aar: $((before / 1024 / 1024)) MB -> $((after / 1024 / 1024)) MB" \
    "（arm64 の本体 .so を jniLibs 側の最小ビルドに差し替え）"
