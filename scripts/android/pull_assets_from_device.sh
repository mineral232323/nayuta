#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — 端末にインストール済みの debug アプリからアセットを吸い出す
#
# 学習済みアセット（`.nv2b` / ONNX / 辞書）は git 管理外なので、別のマシンや
# 新しいワークツリーでは空になる。手元に配布物が無いとき、`adb` で繋がった端末の
# インストール済み APK（`pm path`）を pull して `assets/dict` と `assets/model` を
# 取り戻す。ネットワークからの取得（fetch_assets.sh）と違い、`nayuta-assets` に
# 未公開の `nayuta_v2_p6.nv2b` / `boundary_katakana.onnx` もここから復元できる。
#
# 使い方:
#   bash scripts/android/pull_assets_from_device.sh                 # 端末から
#   bash scripts/android/pull_assets_from_device.sh --serial R5CT... # 端末を指定
#   bash scripts/android/pull_assets_from_device.sh --apk app-debug.apk
#   bash scripts/android/pull_assets_from_device.sh --backup-v1     # 旧 v1 アセットを退避
#
# 前提: 端末で USB デバッグ（または `adb connect <ip>:<port>` の無線デバッグ）が有効。
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASSET_DIR="$REPO_ROOT/android/app/src/main/assets"
APK_CACHE="$REPO_ROOT/.cache/device-apk"
V1_BACKUP="$REPO_ROOT/logs/assets_backup_v1"
PACKAGE="${NAYUTA_PACKAGE:-}"

usage() {
    cat <<'USAGE'
Nayuta — 端末にインストール済みの debug アプリからアセットを吸い出す

使い方:
  bash scripts/android/pull_assets_from_device.sh                  # 接続中の端末から
  bash scripts/android/pull_assets_from_device.sh --serial <serial> # 端末を指定
  bash scripts/android/pull_assets_from_device.sh --apk <apk>       # 手元の APK から
  bash scripts/android/pull_assets_from_device.sh --backup-v1       # 旧 v1 アセットを退避

前提: 端末で USB デバッグ、または `adb connect <ip>:<port>` の無線デバッグが有効。
USAGE
}

SERIAL="${ANDROID_SERIAL:-}"
APK_OVERRIDE=""
BACKUP_V1=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --serial) SERIAL="$2"; shift 2 ;;
        --apk) APK_OVERRIDE="$2"; shift 2 ;;
        --backup-v1) BACKUP_V1=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: 不明な引数: $1" >&2; usage >&2; exit 2 ;;
    esac
done

resolve_adb() {
    if [[ -x "$REPO_ROOT/.android-sdk/platform-tools/adb" ]]; then
        printf '%s\n' "$REPO_ROOT/.android-sdk/platform-tools/adb"
    elif command -v adb >/dev/null 2>&1; then
        command -v adb
    else
        echo "error: adb が見つかりません（scripts/android/setup_sdk.sh か PATH を確認）" >&2
        return 1
    fi
}
ADB="$(resolve_adb)"

# 対象端末を決める（--serial / ANDROID_SERIAL → 接続中の 1 台）
pick_device() {
    local devices
    devices="$("$ADB" devices | awk 'NR > 1 && $2 == "device" { print $1 }')"
    if [[ -n "$SERIAL" ]]; then
        if ! printf '%s\n' "$devices" | grep -qx "$SERIAL"; then
            echo "error: 端末 $SERIAL が見つかりません。接続中の端末:" >&2
            printf '%s\n' "${devices:-（なし）}" >&2
            return 1
        fi
        printf '%s\n' "$SERIAL"
        return 0
    fi
    local count
    count="$(printf '%s\n' "$devices" | grep -c . || true)"
    case "$count" in
        0)
            echo "error: adb に接続中の端末がありません。" >&2
            echo "  USB デバッグを有効にして繋ぐか、無線デバッグなら次を実行:" >&2
            echo "    $ADB connect <端末のIP>:<ポート>" >&2
            echo "  （端末の「ワイヤレス デバッグ」画面に IP:ポートとペア設定コードが出る。" >&2
            echo "    初回は $ADB pair <端末のIP>:<ペア設定ポート> が必要）" >&2
            return 1
            ;;
        1) printf '%s\n' "$devices" ;;
        *)
            echo "error: 端末が複数あります。--serial で 1 台選んでください:" >&2
            printf '%s\n' "$devices" >&2
            return 1
            ;;
    esac
}

mkdir -p "$APK_CACHE"
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT

apks=()
if [[ -n "$APK_OVERRIDE" ]]; then
    if [[ ! -f "$APK_OVERRIDE" ]]; then
        echo "error: APK が見つかりません: $APK_OVERRIDE" >&2
        exit 1
    fi
    echo "==> APK から直接展開: $APK_OVERRIDE"
    apks+=("$APK_OVERRIDE")
else
    SERIAL="$(pick_device)"
    [[ -n "$SERIAL" ]] || exit 1
    echo "==> 端末 $SERIAL ($("$ADB" -s "$SERIAL" shell getprop ro.product.model | tr -d '\r')) を使用"

    # パッケージ指定が無ければ、端末に入っている Nayuta（debug 優先）を拾う。
    # debug は `com.nayuta.ime.debug` として release と同居できる。
    if [[ -z "$PACKAGE" ]]; then
        for candidate in com.nayuta.ime.debug com.nayuta.ime; do
            if [[ -n "$("$ADB" -s "$SERIAL" shell pm path "$candidate" | tr -d '\r')" ]]; then
                PACKAGE="$candidate"
                break
            fi
        done
    fi
    if [[ -z "$PACKAGE" ]]; then
        echo "error: 端末 $SERIAL に Nayuta がインストールされていません" >&2
        exit 1
    fi
    echo "==> package: $PACKAGE"

    mapfile -t apk_paths < <(
        "$ADB" -s "$SERIAL" shell pm path "$PACKAGE" | tr -d '\r' | sed -n 's/^package://p'
    )
    if [[ ${#apk_paths[@]} -eq 0 ]]; then
        echo "error: 端末 $SERIAL に $PACKAGE がインストールされていません" >&2
        exit 1
    fi

    i=0
    for path in "${apk_paths[@]}"; do
        i=$((i + 1))
        out="$APK_CACHE/${i}-$(basename "$path")"
        echo "==> pull: $path"
        "$ADB" -s "$SERIAL" pull "$path" "$out" >/dev/null
        apks+=("$out")
    done
fi

echo "==> assets/dict と assets/model を展開中..."
for apk in "${apks[@]}"; do
    # assets/ 以外（dex / lib / res）は展開しない。対象が無くても unzip が 11 を返すだけなので無視する。
    unzip -q -o "$apk" 'assets/dict/*' 'assets/model/*' -d "$tmp_dir" 2>/dev/null || true
done

if [[ ! -d "$tmp_dir/assets/dict" && ! -d "$tmp_dir/assets/model" ]]; then
    echo "error: APK に assets/dict も assets/model もありませんでした" >&2
    exit 1
fi

mkdir -p "$ASSET_DIR"
for dir in dict model; do
    [[ -d "$tmp_dir/assets/$dir" ]] || continue
    mkdir -p "$ASSET_DIR/$dir"
    cp -r "$tmp_dir/assets/$dir/." "$ASSET_DIR/$dir/"
done

# 旧 v1 Stage 1 アセットの退避（v2 では使わない）
if [[ $BACKUP_V1 -eq 1 ]]; then
    mkdir -p "$V1_BACKUP"
    for f in dict/lexicon.ndict dict/lexicon.tsv dict/bigram.bin model/scorer.onnx; do
        if [[ -f "$ASSET_DIR/$f" ]]; then
            mv "$ASSET_DIR/$f" "$V1_BACKUP/"
            echo "    退避: $f -> logs/assets_backup_v1/"
        fi
    done
fi

# --- 結果表示 --------------------------------------------------------------
echo
echo "==> $ASSET_DIR の内容"
find "$ASSET_DIR" -type f -printf '%10s  %P\n' 2>/dev/null | sort -k2 || ls -lR "$ASSET_DIR"

echo
REQUIRED=(
    "dict/nayuta_v2_p6.nv2b:v2 Stage 1 バンドル"
    "model/boundary_katakana.onnx:境界・カタカナ予測"
    "model/surface_refiner.onnx:v1 Stage 2 表記 Refiner"
    "model/unigram_vocab.tsv:Stage 2 の Unigram 語彙"
    "dict/english.tsv:英単語辞書"
)
missing=0
for entry in "${REQUIRED[@]}"; do
    rel="${entry%%:*}"
    desc="${entry#*:}"
    if [[ -f "$ASSET_DIR/$rel" ]]; then
        echo "  OK      $rel（$desc）"
    else
        echo "  欠落    $rel（$desc）"
        missing=$((missing + 1))
    fi
done

echo
if [[ $missing -eq 0 ]]; then
    echo "==> 必要なアセットが揃いました。ビルド: bash scripts/android/build.sh assembleDebug"
elif [[ ! -f "$ASSET_DIR/dict/nayuta_v2_p6.nv2b" ]]; then
    echo "warn: .nv2b が無いため v2 Stage 1 は動きません（変換はフォールバック）。" >&2
    echo "      この端末の APK は v2 以前のビルドかもしれません。" >&2
    echo "      v2 アセット入りの debug ビルドが入った端末を繋ぎ直してください。" >&2
else
    echo "warn: 不足が $missing 件あります（上記）。" >&2
fi
