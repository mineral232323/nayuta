#!/usr/bin/env bash
# Nayuta 日本語 IME — macOS (InputMethodKit) のバンドル組み立て。
#
#   packaging/macos/build-bundle.sh [--skip-build] [--no-settings] [--skip-ort] [--out DIR]
#
# Apple Silicon (aarch64-apple-darwin) 専用。$OUT_DIR (既定: dist/nayuta-macos-arm64) に:
#
#   Nayuta.app/Contents/Info.plist
#   Nayuta.app/Contents/MacOS/{Nayuta,nayuta-daemon,nayuta-cli,libonnxruntime.dylib}
#   Nayuta.app/Contents/Resources/assets/{dict,model}/...
#   Nayuta.app/Contents/Resources/{ja.lproj,menu_*.pdf,...}
#   Nayuta.app/Contents/Helpers/Nayuta Settings.app/Contents/{Info.plist,MacOS,Resources}
#   install.sh, uninstall.sh, README.md
#
# を組み立て、内側から順に ad-hoc 署名 (codesign --sign -) してから
# dist/nayuta-macos-arm64.zip と dist/SHA256SUMS-macos.txt を作る。
#
# データ (assets/) を Contents/MacOS/ に置くと codesign --strict が失敗するため、コードと
# リソースは厳密に分離する (docs/desktop/MACOS_PLAN.md §2.3)。
#
# Environment:
#   NAYUTA_ORT_LIB       libonnxruntime.dylib のパス (--skip-ort 以外では必須)
#   NAYUTA_ASSETS_DIR    アセットのディレクトリ (既定: <repo>/assets。scripts/desktop/fetch_assets.py)
#   NAYUTA_VERSION       Info.plist に記録するバージョン (既定: git describe)
#   NAYUTA_SKIP_BUILD    0 以外 = ビルドしない (--skip-build と同じ)
#   OUT_DIR              出力ディレクトリ (既定: <repo>/dist/nayuta-macos-arm64)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
cd "$REPO_ROOT"

TARGET_TRIPLE="aarch64-apple-darwin"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist/nayuta-macos-arm64}"
ASSETS_DIR="${NAYUTA_ASSETS_DIR:-$REPO_ROOT/assets}"
ORT_LIB="${NAYUTA_ORT_LIB:-}"
SKIP_BUILD="${NAYUTA_SKIP_BUILD:-0}"
WITH_SETTINGS=1
SKIP_ORT=0

usage() {
  sed -n '2,/^set -euo pipefail$/p' "${BASH_SOURCE[0]:-$0}" | sed '$d' | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
  --skip-build) SKIP_BUILD=1 ;;
  --no-settings) WITH_SETTINGS=0 ;;
  --skip-ort) SKIP_ORT=1 ;;
  --out)
    shift
    OUT_DIR="${1:?--out needs a directory}"
    ;;
  --out=*) OUT_DIR="${1#--out=}" ;;
  -h | --help)
    usage
    exit 0
    ;;
  *)
    echo "error: unknown option: $1" >&2
    exit 1
    ;;
  esac
  shift
done

log() { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
die() {
  printf '\033[31merror:\033[0m %s\n' "$*" >&2
  exit 1
}

[ "$(uname -s)" = "Darwin" ] ||
  die "this script only runs on macOS (Nayuta.app is assembled and signed here)"

VERSION="${NAYUTA_VERSION:-}"
if [ -z "$VERSION" ]; then
  VERSION="$(git -C "$REPO_ROOT" describe --tags --abbrev=0 2>/dev/null || echo "0.0.0-dev")"
fi
VERSION="${VERSION#v}"

RELEASE_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/target}/$TARGET_TRIPLE/release"
SWIFT_PACKAGE="frontends/macos"

[ -f "$SWIFT_PACKAGE/Package.swift" ] ||
  die "missing $SWIFT_PACKAGE/Package.swift (the Swift IMKit frontend)"
[ -f "$SWIFT_PACKAGE/Info.plist.in" ] ||
  die "missing $SWIFT_PACKAGE/Info.plist.in (the IMKit bundle template)"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
# デーモンと CLI は Contents/MacOS/ に同居させる。nayuta-client は current_exe() の親から
# nayuta-daemon を探すので、これだけで自動起動が効く (docs/desktop/MACOS_PLAN.md §3.2)。
# nayuta-client-ffi は Swift から静的リンクする (libnayuta_client_ffi.a)。
if [ "$SKIP_BUILD" = 0 ]; then
  log "building release binaries ($TARGET_TRIPLE)"
  cargo build --release --target "$TARGET_TRIPLE" \
    -p nayuta-daemon -p nayuta-cli -p nayuta-client-ffi

  if [ "$WITH_SETTINGS" -eq 1 ]; then
    log "building nayuta-settings (tauri, outside the workspace)"
    # アプリは workspace から exclude されているので自前の target ディレクトリを持つ。
    cargo build --release --target "$TARGET_TRIPLE" \
      --manifest-path apps/nayuta-settings/Cargo.toml
  fi

  # nayuta-client-ffi は staticlib/cdylib の両方を同じ target ディレクトリへ出すため、
  # `-L... -lnayuta_client_ffi` だと macOS の ld64 が .dylib を優先してしまう。.a を直接渡す。
  log "building the Swift IMKit frontend"
  swift build --package-path "$SWIFT_PACKAGE" -c release --arch arm64 \
    -Xlinker "$RELEASE_DIR/libnayuta_client_ffi.a"
fi

[ -f "$RELEASE_DIR/nayuta-daemon" ] || die "missing $RELEASE_DIR/nayuta-daemon"
[ -f "$RELEASE_DIR/nayuta-cli" ] || die "missing $RELEASE_DIR/nayuta-cli"
[ -f "$RELEASE_DIR/libnayuta_client_ffi.a" ] ||
  die "missing $RELEASE_DIR/libnayuta_client_ffi.a (cargo build -p nayuta-client-ffi)"

# SwiftPM は --arch 付きだと .build/<triple>/release に吐くので、パスは推測せずに問い合わせる。
SWIFT_BIN_DIR="$(swift build --package-path "$SWIFT_PACKAGE" -c release --arch arm64 \
  -Xlinker "$RELEASE_DIR/libnayuta_client_ffi.a" --show-bin-path)"
# 実行ファイル名は Package.swift の executable product 名 (`NayutaIM`) になる。バンドル内では
# Info.plist の CFBundleExecutable (`Nayuta`) に合わせてリネームして配置する (§2.3)。
# 名前がずれると IMKit が実行ファイルを見つけられず、入力ソースが無言で起動しない。
SWIFT_EXECUTABLE="NayutaIM"
BUNDLE_EXECUTABLE="Nayuta"
SWIFT_BIN="$SWIFT_BIN_DIR/$SWIFT_EXECUTABLE"
if [ ! -x "$SWIFT_BIN" ]; then
  SWIFT_BIN="$(find "$SWIFT_BIN_DIR" -maxdepth 1 -type f -name "$SWIFT_EXECUTABLE" -perm -u+x 2>/dev/null | head -n1 || true)"
fi
[ -n "$SWIFT_BIN" ] && [ -x "$SWIFT_BIN" ] ||
  die "the Swift build produced no $SWIFT_EXECUTABLE executable in $SWIFT_BIN_DIR"

# ---------------------------------------------------------------------------
# Symbol check: the C ABI must be statically linked
# ---------------------------------------------------------------------------
# 動的リンクのまま残っていると、バンドル単体では起動時に dyld が落ちる (実行して初めて分かる)。
if nm -u "$SWIFT_BIN" 2>/dev/null | grep -qE "nayuta_(client|session)_"; then
  nm -u "$SWIFT_BIN" | grep -E "nayuta_(client|session)_" >&2
  die "libnayuta_client_ffi.a is not linked statically into Nayuta"
fi
log "Nayuta statically links the nayuta-client C ABI"

# ---------------------------------------------------------------------------
# Bundle skeleton
# ---------------------------------------------------------------------------
log "assembling ${OUT_DIR#$REPO_ROOT/}"
rm -rf "$OUT_DIR"
APP_DIR="$OUT_DIR/Nayuta.app"
CONTENTS="$APP_DIR/Contents"
mkdir -p "$CONTENTS/MacOS" "$CONTENTS/Resources"

sed "s|@VERSION@|$VERSION|g" "$SWIFT_PACKAGE/Info.plist.in" >"$CONTENTS/Info.plist"
chmod 0644 "$CONTENTS/Info.plist"

install -m 0755 "$SWIFT_BIN" "$CONTENTS/MacOS/$BUNDLE_EXECUTABLE"
install -m 0755 "$RELEASE_DIR/nayuta-daemon" "$RELEASE_DIR/nayuta-cli" "$CONTENTS/MacOS/"

# ---------------------------------------------------------------------------
# Resources (IMKit の入力モード定義 + 辞書・モデル)
# ---------------------------------------------------------------------------
if [ -d "$SWIFT_PACKAGE/Resources" ]; then
  # ja.lproj/InfoPlist.strings と menu_*.pdf。ドットファイルは無い前提で足りる。
  cp -R "$SWIFT_PACKAGE/Resources/." "$CONTENTS/Resources/"
fi
[ -f "$CONTENTS/Resources/ja.lproj/InfoPlist.strings" ] ||
  warn "missing $SWIFT_PACKAGE/Resources/ja.lproj/InfoPlist.strings (no input source display name)"

[ -f "$ASSETS_DIR/dict/nayuta_v2_p6.nv2b" ] ||
  die "no v2 dictionary at $ASSETS_DIR/dict/nayuta_v2_p6.nv2b; run scripts/desktop/fetch_assets.py first"
[ -f "$ASSETS_DIR/model/boundary_katakana.onnx" ] ||
  die "assets/model/boundary_katakana.onnx is missing; run scripts/desktop/fetch_assets.py first"
log "copying assets from ${ASSETS_DIR#$REPO_ROOT/}"
mkdir -p "$CONTENTS/Resources/assets"
# エンジンが読むのは dict/ と model/ だけ。Android 用の他のツリーはここでは死荷重になる。
cp -RL "$ASSETS_DIR/dict" "$CONTENTS/Resources/assets/"
cp -RL "$ASSETS_DIR/model" "$CONTENTS/Resources/assets/"
# v2 Hybrid は .nv2b（Stage 1 辞書）+ boundary_katakana.onnx で ready になる。
# 旧 v1 の lexicon.ndict / scorer.onnx / vocab.txt は同梱しない。
[ -f "$CONTENTS/Resources/assets/dict/nayuta_v2_p6.nv2b" ] ||
  die "assets/dict/nayuta_v2_p6.nv2b is missing; the engine cannot convert without it"
[ -f "$CONTENTS/Resources/assets/model/boundary_katakana.onnx" ] ||
  die "assets/model/boundary_katakana.onnx is missing"
# 2 段目 表記 Refiner と英単語辞書は任意。無くても変換は動くので警告だけ出す。
for optional in model/surface_refiner.onnx model/unigram_vocab.tsv dict/english.tsv; do
  [ -f "$CONTENTS/Resources/assets/$optional" ] ||
    warn "assets/$optional is missing (optional)"
done
chmod -R u+rwX,go+rX,go-w "$CONTENTS/Resources/assets"

# ---------------------------------------------------------------------------
# ONNX Runtime
# ---------------------------------------------------------------------------
ORT_BUNDLED=0
if [ "$SKIP_ORT" -eq 0 ]; then
  if [ -z "$ORT_LIB" ]; then
    for candidate in \
      "$REPO_ROOT/target/onnxruntime/libonnxruntime.dylib" \
      "$RELEASE_DIR/libonnxruntime.dylib"; do
      if [ -f "$candidate" ]; then
        ORT_LIB="$candidate"
        break
      fi
    done
  fi
  [ -n "$ORT_LIB" ] && [ -f "$ORT_LIB" ] ||
    die "libonnxruntime.dylib not found; set NAYUTA_ORT_LIB=/path/to/libonnxruntime.dylib"
  log "bundling ${ORT_LIB}"
  # nayuta-engine は exe と同じディレクトリの libonnxruntime.dylib を自動で拾う。
  install -m 0755 "$ORT_LIB" "$CONTENTS/MacOS/libonnxruntime.dylib"
  install_name_tool -id @rpath/libonnxruntime.dylib "$CONTENTS/MacOS/libonnxruntime.dylib"
  ORT_BUNDLED=1
else
  warn "--skip-ort: the bundle has no libonnxruntime.dylib (the engine stays Degraded)"
fi

# ---------------------------------------------------------------------------
# Nayuta Settings.app (Tauri v2, IME メニューの「設定…」から起動する)
# ---------------------------------------------------------------------------
SETTINGS_APP="$CONTENTS/Helpers/Nayuta Settings.app"
SETTINGS_INSTALLED=0
if [ "$WITH_SETTINGS" -eq 1 ]; then
  SETTINGS_BIN=""
  for candidate in \
    "$RELEASE_DIR/nayuta-settings" \
    "$REPO_ROOT/apps/nayuta-settings/target/$TARGET_TRIPLE/release/nayuta-settings" \
    "$REPO_ROOT/apps/nayuta-settings/target/release/nayuta-settings"; do
    if [ -f "$candidate" ]; then
      SETTINGS_BIN="$candidate"
      break
    fi
  done
  if [ -n "$SETTINGS_BIN" ]; then
    log "assembling Nayuta Settings.app from ${SETTINGS_BIN#$REPO_ROOT/}"
    mkdir -p "$SETTINGS_APP/Contents/MacOS" "$SETTINGS_APP/Contents/Resources"
    install -m 0755 "$SETTINGS_BIN" "$SETTINGS_APP/Contents/MacOS/nayuta-settings"

    # アイコンは icon.png (128x128) から .icns を作る。iconutil / sips が無い環境では
    # PNG をそのまま同梱し、Info.plist の CFBundleIconFile もそちらを指す。
    ICON_SOURCE="$REPO_ROOT/apps/nayuta-settings/icons/icon.png"
    ICON_FILE=""
    if [ -f "$ICON_SOURCE" ] && command -v iconutil >/dev/null 2>&1 &&
      command -v sips >/dev/null 2>&1; then
      ICONSET_PARENT="$(mktemp -d)"
      ICONSET="$ICONSET_PARENT/icon.iconset"
      mkdir -p "$ICONSET"
      for size in 16 32 128 256 512; do
        sips -z "$size" "$size" "$ICON_SOURCE" \
          --out "$ICONSET/icon_${size}x${size}.png" >/dev/null 2>&1 || true
        double=$((size * 2))
        sips -z "$double" "$double" "$ICON_SOURCE" \
          --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null 2>&1 || true
      done
      if iconutil -c icns "$ICONSET" -o "$SETTINGS_APP/Contents/Resources/icon.icns" 2>/dev/null; then
        ICON_FILE="icon.icns"
      else
        rm -f "$SETTINGS_APP/Contents/Resources/icon.icns"
        warn "iconutil could not build icon.icns; falling back to icon.png"
      fi
      rm -rf "$ICONSET_PARENT"
    fi
    if [ -z "$ICON_FILE" ] && [ -f "$ICON_SOURCE" ]; then
      install -m 0644 "$ICON_SOURCE" "$SETTINGS_APP/Contents/Resources/icon.png"
      ICON_FILE="icon.png"
    fi

    # Tauri が実際に読むのは tauri.conf.json 側だが、`open -a` で起動するために
    # バンドルとして最低限のキーだけを持つ Info.plist を組み立てる。
    cat >"$SETTINGS_APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>ja</string>
  <key>CFBundleExecutable</key>
  <string>nayuta-settings</string>
  <key>CFBundleIdentifier</key>
  <string>dev.nayuta.settings</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Nayuta Settings</string>
  <key>CFBundleDisplayName</key>
  <string>Nayuta Settings</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>$VERSION</string>
  <key>CFBundleVersion</key>
  <string>$VERSION</string>
  <key>CFBundleIconFile</key>
  <string>${ICON_FILE:-icon.icns}</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <!-- 設定ウィンドウを閉じたら終了する常駐禁止のアプリなので、LSUIElement は false。 -->
  <key>LSUIElement</key>
  <false/>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF
    chmod 0644 "$SETTINGS_APP/Contents/Info.plist"
    SETTINGS_INSTALLED=1
  else
    warn "no nayuta-settings binary found; the bundle has no settings app"
  fi
fi

# ---------------------------------------------------------------------------
# Ad-hoc signing (内側から順に)
# ---------------------------------------------------------------------------
# --deep の一発署名は非推奨で、ネストした .app / .dylib で壊れやすい。個別に署名してから
# 最後に --deep --strict で検証する (docs/desktop/MACOS_PLAN.md §5.1)。
log "signing the bundle (ad-hoc)"
if [ "$ORT_BUNDLED" -eq 1 ]; then
  codesign --force --sign - "$CONTENTS/MacOS/libonnxruntime.dylib"
fi
codesign --force --sign - "$CONTENTS/MacOS/nayuta-daemon"
codesign --force --sign - "$CONTENTS/MacOS/nayuta-cli"
if [ "$SETTINGS_INSTALLED" -eq 1 ]; then
  codesign --force --sign - "$SETTINGS_APP/Contents/MacOS/nayuta-settings"
  codesign --force --sign - "$SETTINGS_APP"
fi
codesign --force --sign - "$APP_DIR"

log "verifying the signature"
codesign --verify --deep --strict --verbose=2 "$APP_DIR"

# ---------------------------------------------------------------------------
# Documentation and installer scripts
# ---------------------------------------------------------------------------
install -m 0755 packaging/macos/install.sh "$OUT_DIR/install.sh"
install -m 0755 packaging/macos/uninstall.sh "$OUT_DIR/uninstall.sh"
install -m 0644 packaging/macos/README.md "$OUT_DIR/README.md"

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
SIZE="$(du -sh "$OUT_DIR" | cut -f1)"
log "bundle ready: ${OUT_DIR#$REPO_ROOT/} ($SIZE, version $VERSION)"
find "$OUT_DIR" -maxdepth 3 -mindepth 1 | sed "s|$OUT_DIR|.|" | sort | sed 's/^/    /'

# Finder で展開しても実行権限とシンボリックリンクが保たれるよう ditto を使う (zip コマンド不可)。
DIST_DIR="$REPO_ROOT/dist"
ZIP_NAME="$(basename "$OUT_DIR").zip"
ZIP_PATH="$DIST_DIR/$ZIP_NAME"
mkdir -p "$DIST_DIR"
log "packing ${ZIP_PATH#$REPO_ROOT/}"
rm -f "$ZIP_PATH"
ditto -c -k --keepParent "$OUT_DIR" "$ZIP_PATH"
(cd "$DIST_DIR" && shasum -a 256 "$ZIP_NAME" >SHA256SUMS-macos.txt)
log "archive: ${ZIP_PATH#$REPO_ROOT/} ($(du -h "$ZIP_PATH" | cut -f1))"
cat "$DIST_DIR/SHA256SUMS-macos.txt"
