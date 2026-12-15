#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Nayuta — 学習済みアセットを配布物から取り出す
#
# モデルと辞書はリポジトリに入っていない。学習から作り直すには Wikipedia ダンプと
# GPU が必要なので、開発環境のブートストラップ用に次の順で揃える。
#
#   1. リリース済み APK（署名済み release / 旧 debug のどちらでも可）の中の assets/
#   2. `nayuta-assets` の v2 Stage 1 リリース（.nv2b + boundary_katakana.onnx）
#   3. `nayuta-assets` の 2 段目表記 Refiner（surface_refiner.onnx + unigram_vocab.tsv）
#
# 使い方:
#   bash scripts/android/fetch_assets.sh
#   NAYUTA_RELEASE_TAG=v0.2.4-pre bash scripts/android/fetch_assets.sh
#   NAYUTA_V2_TAG=v2-p6-tier3-mid-r018 bash scripts/android/fetch_assets.sh
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ASSET_DIR="$REPO_ROOT/android/app/src/main/assets"
TAG="${NAYUTA_RELEASE_TAG:-v0.2.5-pre}"
CACHE_DIR="$REPO_ROOT/.cache/release"

fetch_url() {  # fetch_url <out> <url> — curl 失敗時は python urllib でフォールバック
    local out=$1 url=$2
    if curl -sS -L --fail -o "$out" "$url"; then
        return 0
    fi
    rm -f "$out"
    python3 - "$out" "$url" <<'PYEOF'
import sys
import urllib.request

urllib.request.urlretrieve(sys.argv[2], sys.argv[1])
PYEOF
}

hash_file() {  # sha256（sha256sum 無しの環境では shasum）
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    else
        shasum -a 256 "$1" | cut -d' ' -f1
    fi
}

# origin から owner/repo を取る（fork でも動くように）
REMOTE="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || true)"
SLUG="$(printf '%s' "$REMOTE" | sed -E 's#.*github\.com[/:]##; s#\.git$##')"
if [[ -z "$SLUG" ]]; then
    echo "error: git remote origin から GitHub リポジトリを特定できません" >&2
    exit 1
fi

# APK 名の候補（署名済み release を優先し、debug 署名時代の配布物も後方互換で試す）
#   v0.2.6-pre → nayuta-0.2.6-release.apk / nayuta-v0.2.6-release.apk
#              → nayuta-0.2.6-debug.apk   / nayuta-v0.2.6-debug.apk（旧形式）
BASE_NEW="${TAG#v}"; BASE_NEW="${BASE_NEW%-pre}"
BASE_OLD="${TAG%-pre}"

mkdir -p "$CACHE_DIR"
APK_NAME=""
for flavor in release debug; do
    for base in "$BASE_NEW" "$BASE_OLD"; do
        cand="nayuta-${base}-${flavor}.apk"
        APK="$CACHE_DIR/$cand"
        if [[ -f "$APK" ]]; then
            APK_NAME="$cand"
            echo "==> APK は取得済み: $APK"
            break 2
        fi
        URL="https://github.com/$SLUG/releases/download/$TAG/$cand"
        echo "==> APK を取得中: $URL"
        if fetch_url "$APK" "$URL"; then
            APK_NAME="$cand"
            break 2
        fi
        rm -f "$APK"
    done
done
if [[ -z "$APK_NAME" ]]; then
    echo "error: タグ $TAG の APK が見つかりません（新旧両形式を試しました）" >&2
    exit 1
fi
APK="$CACHE_DIR/$APK_NAME"

echo "==> assets/dict と assets/model を展開中..."
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
unzip -q "$APK" 'assets/*' -d "$tmp_dir"
if [[ ! -d "$tmp_dir/assets/dict" && ! -d "$tmp_dir/assets/model" ]]; then
    echo "error: APK に assets/dict も assets/model もありません" >&2
    exit 1
fi

# AGP が生成する assets/dexopt/ などは取り込まない（release ビルドで重複するため）
mkdir -p "$ASSET_DIR"
for dir in dict model; do
    if [[ -d "$tmp_dir/assets/$dir" ]]; then
        mkdir -p "$ASSET_DIR/$dir"
        cp -r "$tmp_dir/assets/$dir/." "$ASSET_DIR/$dir/"
    fi
done

# ---------------------------------------------------------------------------
# 再ランク済みスコアラー overlay（GitHub: Mineral232323/nayuta-assets）
#
# Cost-Fused Full-Lexicon Listwise で再学習した int8 ONNX（v6）を
# 取得して model/scorer.onnx を差し替える。sha256 が一致しなければ失敗する。
#
# **Android では既定で取得しない**。v1 Stage 1（`LatticeConverter` + `BertScorer`）は
# `Converters.kt` から参照されておらず、`scorer.onnx`（APK 内で約 11 MB）は
# 配布 APK では未使用のため。読み手は例外を握って辞書のみへ降格するので、
# アセットが無くても IME は動く（デバッグ用途で有効化したいときだけ 1 にする）。
#
#   有効化:   NAYUTA_V3_SCORER=1
#   差し替え: NAYUTA_SCORER_REPO / NAYUTA_SCORER_TAG / NAYUTA_SCORER_SHA256
# ---------------------------------------------------------------------------
if [[ "${NAYUTA_V3_SCORER:-0}" == 1 ]]; then
    scorer_repo="${NAYUTA_SCORER_REPO:-Mineral232323/nayuta-assets}"
    scorer_tag="${NAYUTA_SCORER_TAG:-model-v6-rerank}"
    scorer_url="https://github.com/$scorer_repo/releases/download/$scorer_tag/scorer.onnx"
    expected_sha="${NAYUTA_SCORER_SHA256:-f739138d551ca6803753d805a63d8a2f65a25f9eb7e93aabcaf1d550427d6e52}"

    echo "==> 再ランク済み scorer を取得中: $scorer_url"
    mkdir -p "$ASSET_DIR/model"
    if ! fetch_url "$ASSET_DIR/model/scorer.onnx" "$scorer_url"; then
        echo "error: scorer の取得に失敗しました" >&2
        exit 1
    fi
    actual_sha="$(hash_file "$ASSET_DIR/model/scorer.onnx")"
    if [[ -n "$expected_sha" && "$actual_sha" != "$expected_sha" ]]; then
        echo "error: scorer.onnx の sha256 が一致しません" >&2
        echo "       expected: $expected_sha" >&2
        echo "       got:      $actual_sha" >&2
        exit 1
    fi
    echo "    scorer.onnx sha256=$actual_sha"
else
    # 前のリリース APK から展開した v1 アセットを残すと、未使用の 11 MB が同梱される。
    if [[ -f "$ASSET_DIR/model/scorer.onnx" || -f "$ASSET_DIR/model/vocab.txt" ]]; then
        rm -f "$ASSET_DIR/model/scorer.onnx" "$ASSET_DIR/model/vocab.txt"
        echo "==> v1 スコアラーは同梱しません（scorer.onnx / vocab.txt を削除）"
    fi
fi

# ---------------------------------------------------------------------------
# 2 段目 表記 Refiner overlay（GitHub: Mineral232323/nayuta-assets）
#
# v7 の ModernBERT-ja 70M Phase C（path_frozen, nomlpwo, int8）Refiner を取得して
# model/surface_refiner.onnx を置く。Phase 1 の表記文リランカー
# （surface_reranker.onnx）はこの 1 本に置き換えたので取得しない。
# 同じリリースから Unigram 語彙（unigram_vocab.tsv）も取得する。subword 版
# Refiner は語彙と組で動くため、片方だけ残すと不整合になる。
# ダウンロードに成功したときは必ず sha256 を検証し、不一致なら失敗させる。
#
# まだ nayuta-assets に未公開の間も CI を落とさないよう、取得失敗時の既定は
# 「warning を出して 2 段目なしで続行」（NAYUTA_REFINER_REQUIRED=1 でエラー終了）。
# そのときは surface_refiner.onnx と unigram_vocab.tsv の両方を削除する。
# model/vocab.txt（旧 wordpiece 語彙）は他の用途でも使うので消さない。
#
#   無効化:   NAYUTA_SURFACE_REFINER=0
#   必須化:   NAYUTA_REFINER_REQUIRED=1
#   差し替え: NAYUTA_REFINER_REPO / NAYUTA_REFINER_TAG / NAYUTA_REFINER_SHA256
#             NAYUTA_UNIGRAM_VOCAB_SHA256
# ---------------------------------------------------------------------------
if [[ "${NAYUTA_SURFACE_REFINER:-1}" == 1 ]]; then
    refiner_repo="${NAYUTA_REFINER_REPO:-Mineral232323/nayuta-assets}"
    refiner_tag="${NAYUTA_REFINER_TAG:-model-surface-refiner-v7-70m}"
    refiner_base="https://github.com/$refiner_repo/releases/download/$refiner_tag"
    refiner_url="$refiner_base/surface_refiner.onnx"
    refiner_sha="${NAYUTA_REFINER_SHA256:-0bdacc16566d7920e079ef93c20b883752243f281db7d2edf644ff860bc6cf95}"
    unigram_url="$refiner_base/unigram_vocab.tsv"
    unigram_sha="${NAYUTA_UNIGRAM_VOCAB_SHA256:-7ab45a751ef2f15ff1aae004b53de86030b037cc481d81b8ff06aae8cf3dcee0}"

    echo "==> 2 段目 表記 Refiner を取得中: $refiner_url"
    mkdir -p "$ASSET_DIR/model"
    if fetch_url "$ASSET_DIR/model/surface_refiner.onnx" "$refiner_url"; then
        actual_sha="$(hash_file "$ASSET_DIR/model/surface_refiner.onnx")"
        if [[ -n "$refiner_sha" && "$actual_sha" != "$refiner_sha" ]]; then
            echo "error: surface_refiner.onnx の sha256 が一致しません" >&2
            echo "       expected: $refiner_sha" >&2
            echo "       got:      $actual_sha" >&2
            exit 1
        fi
        echo "    surface_refiner.onnx sha256=$actual_sha"

        echo "==> Unigram 語彙を取得中: $unigram_url"
        if fetch_url "$ASSET_DIR/model/unigram_vocab.tsv" "$unigram_url"; then
            unigram_actual="$(hash_file "$ASSET_DIR/model/unigram_vocab.tsv")"
            if [[ -n "$unigram_sha" && "$unigram_actual" != "$unigram_sha" ]]; then
                # 壊れた語彙を残すと subword 版 Refiner が誤動作するので消してから失敗
                rm -f "$ASSET_DIR/model/unigram_vocab.tsv"
                echo "error: unigram_vocab.tsv の sha256 が一致しません" >&2
                echo "       expected: $unigram_sha" >&2
                echo "       got:      $unigram_actual" >&2
                exit 1
            fi
            echo "    unigram_vocab.tsv sha256=$unigram_actual"
        else
            # 語彙だけ欠けると subword 版 Refiner 単体で不整合になるので両方消す
            rm -f "$ASSET_DIR/model/surface_refiner.onnx" "$ASSET_DIR/model/unigram_vocab.tsv"
            if [[ "${NAYUTA_REFINER_REQUIRED:-0}" == 1 ]]; then
                echo "error: unigram_vocab.tsv の取得に失敗しました" >&2
                exit 1
            fi
            echo "warning: unigram_vocab.tsv を取得できませんでした（2 段目なしで続行）" >&2
        fi
    else
        # 途中まで書かれたファイルを残すと次回のビルドで壊れた ONNX を同梱してしまう
        rm -f "$ASSET_DIR/model/surface_refiner.onnx"
        if [[ "${NAYUTA_REFINER_REQUIRED:-0}" == 1 ]]; then
            echo "error: surface_refiner.onnx の取得に失敗しました" >&2
            exit 1
        fi
        echo "warning: surface_refiner.onnx を取得できませんでした（2 段目なしで続行）" >&2
    fi
    # APK キャッシュ由来の Phase 1 モデルが残っていると 2 重同梱になるので消す
    rm -f "$ASSET_DIR/model/surface_reranker.onnx"
fi

# ---------------------------------------------------------------------------
# v2 Stage 1 バンドル（GitHub: Mineral232323/nayuta-assets）
#
# v2 の Stage 1（`NativeV2Backend`）は `dict/nayuta_v2_p6.nv2b` 1 本を mmap して
# 動く。Mozc 115.5 万エントリ + ruri-v3 128d Int8 + 疎連鎖テーブル + 同音異義語
# 残差をまとめたもので、ネイティブ実装は `crates/nayuta-decoder` にあり、
# ビルド済みの `jniLibs/arm64-v8a/libnayuta_decoder.so` を同梱している
# (`scripts/android/build-decoder.sh` で再生成する)。文字境界/カタカナ予測の
# `model/boundary_katakana.onnx` も同じリリースから取得する。
#
# バンドルは APK 内で非圧縮（STORED）にする必要がある（`AssetManager.openFd()`
# で mmap するため）。`app/build.gradle.kts` の `androidResources.noCompress` に
# `nv2b` が入っていることが前提。
#
#   無効化:   NAYUTA_V2_BUNDLE=0
#   必須化:   NAYUTA_V2_REQUIRED=1
#   差し替え: NAYUTA_V2_REPO / NAYUTA_V2_TAG
#             NAYUTA_V2_BUNDLE_SHA256 / NAYUTA_BOUNDARY_SHA256
# ---------------------------------------------------------------------------
if [[ "${NAYUTA_V2_BUNDLE:-1}" == 1 ]]; then
    v2_repo="${NAYUTA_V2_REPO:-Mineral232323/nayuta-assets}"
    v2_tag="${NAYUTA_V2_TAG:-v2-p6-tier3-mid-r018}"
    v2_base="https://github.com/$v2_repo/releases/download/$v2_tag"

    fetch_v2_asset() {  # dir name expected_sha
        local dir=$1 name=$2 sha=$3 url="$v2_base/$2"
        echo "==> v2 アセットを取得中: $url"
        mkdir -p "$ASSET_DIR/$dir"
        if ! fetch_url "$ASSET_DIR/$dir/$name" "$url"; then
            # 途中まで書かれたファイルを残すと壊れたバンドルを同梱してしまう
            rm -f "$ASSET_DIR/$dir/$name"
            echo "warning: $name の取得に失敗しました" >&2
            return 1
        fi
        local actual
        actual="$(hash_file "$ASSET_DIR/$dir/$name")"
        if [[ -n "$sha" && "$actual" != "$sha" ]]; then
            rm -f "$ASSET_DIR/$dir/$name"
            echo "error: $name の sha256 が一致しません" >&2
            echo "       expected: $sha" >&2
            echo "       got:      $actual" >&2
            return 1
        fi
        echo "    $name sha256=$actual"
    }

    v2_ok=1
    fetch_v2_asset dict nayuta_v2_p6.nv2b \
        "${NAYUTA_V2_BUNDLE_SHA256:-06c2e4c76a749e5ccf4bacdddb2715d9a1ac11ddb2fa387eed00d2ef1534f6f6}" || v2_ok=0
    fetch_v2_asset model boundary_katakana.onnx \
        "${NAYUTA_BOUNDARY_SHA256:-1db55cf0feac8c18f82b5be2b152ab2f974ff3fe27368ba6ebb467d44b466a0e}" || v2_ok=0

    if [[ $v2_ok -eq 0 ]]; then
        if [[ "${NAYUTA_V2_REQUIRED:-0}" == 1 ]]; then
            echo "error: v2 アセットを取得できませんでした" >&2
            exit 1
        fi
        echo "warning: v2 アセットが揃っていません（Stage 1 なしで続行）" >&2
        echo "         端末のアプリから取り出す場合: bash scripts/android/pull_assets_from_device.sh" >&2
    fi
fi

# v2 バンドルがあるビルドでは v1 Stage 1 の辞書・bigram を同梱しない
V2_MODE=0
if [[ -f "$ASSET_DIR/dict/nayuta_v2_p6.nv2b" ]]; then
    V2_MODE=1
fi

# ---------------------------------------------------------------------------
# 辞書 / bigram overlay（GitHub: Mineral232323/nayuta-assets の v6 リリース）
#
# 前回リリースの APK に入っている dict/ は旧世代（22万語辞書 / 10万語 bigram）。
# v6 の「50万読み辞書（mmap 用 lexicon.ndict）」と「20万語 bigram（bigram.bin）」を
# 取得して上書きする。sha256 が一致しなければ失敗する。
#
#   無効化:   NAYUTA_V3_ASSETS=0
#   差し替え: NAYUTA_ASSETS_REPO / NAYUTA_ASSETS_TAG
#             NAYUTA_LEXICON_SHA256 / NAYUTA_BIGRAM_SHA256
# ---------------------------------------------------------------------------
if [[ $V2_MODE -eq 1 && "${NAYUTA_V3_ASSETS:-}" != 1 ]]; then
    # v2 の Stage 1 は .nv2b が辞書を内包するため、v1 の lexicon / bigram は不要。
    # 同梱すると APK が約 27MB 太るだけなので既定では取得しない。
    echo "==> v2 バンドルを使うため旧 dict/bigram（lexicon.ndict / bigram.bin）は取得しません"
    echo "    強制取得: NAYUTA_V3_ASSETS=1 bash scripts/android/fetch_assets.sh"
    # APK から展開した旧辞書が残ると、使わないアセットがそのまま APK に入る
    rm -f "$ASSET_DIR/dict/lexicon.tsv" "$ASSET_DIR/dict/lexicon.tsv.gz" \
          "$ASSET_DIR/dict/lexicon.ndict" "$ASSET_DIR/dict/bigram.bin"
elif [[ "${NAYUTA_V3_ASSETS:-1}" == 1 ]]; then
    assets_repo="${NAYUTA_ASSETS_REPO:-Mineral232323/nayuta-assets}"
    assets_tag="${NAYUTA_ASSETS_TAG:-v6}"
    assets_base="https://github.com/$assets_repo/releases/download/$assets_tag"
    mkdir -p "$ASSET_DIR/dict"
    fetch_v3_asset() {  # name expected_sha
        local name=$1 sha=$2 url="$assets_base/$1"
        echo "==> v3 アセットを取得中: $url"
        if ! fetch_url "$ASSET_DIR/dict/$name" "$url"; then
            echo "error: v3 アセットの取得に失敗しました: $name" >&2
            return 1
        fi
        local actual
        actual="$(hash_file "$ASSET_DIR/dict/$name")"
        if [[ -n "$sha" && "$actual" != "$sha" ]]; then
            echo "error: $name の sha256 が一致しません" >&2
            echo "       expected: $sha" >&2
            echo "       got:      $actual" >&2
            return 1
        fi
        echo "    $name sha256=$actual"
    }
    fetch_v3_asset lexicon.ndict "${NAYUTA_LEXICON_SHA256:-e52bdbb6911e9a8fa57ec3d1d3e8cd311f67ba1e313ee23c65faef7930d93257}" || exit 1
    fetch_v3_asset bigram.bin "${NAYUTA_BIGRAM_SHA256:-ffd26dfc5f8d0e6f5091fd2365f6cd547d3049215299fd28608f4cafd953fa26}" || exit 1
    # 旧形式の辞書が残っていると APK に二重同梱されるので消す
    rm -f "$ASSET_DIR/dict/lexicon.tsv" "$ASSET_DIR/dict/lexicon.tsv.gz"
fi

# APK から展開したアセットは aapt が .gz を解凍した形（english.tsv など）になる。
# 元の .gz が残っているとリソース重複でビルドが失敗するので、解凍済みがあれば消す。
if [[ -f "$ASSET_DIR/dict/english.tsv" ]]; then
    rm -f "$ASSET_DIR/dict/english.tsv.gz"
fi

# ---------------------------------------------------------------------------
# 取得したアセットの軽量化（再学習なし・変換結果はビット一致）
#
# 配布物のサイズはほぼ assets が占める。取得直後に次の 2 つを実行して、
# 学習済みの数値を捨てずに APK を小さくする（詳細は各スクリプトの docstring）。
#
#   scripts/assets/slim_nv2b.py     ... .nv2b の到達不能な意味テーブル行を削る
#   scripts/assets/pack_nv2b_v2.py  ... .nv2b を詰めたレイアウト (v2) に組み替える
#   scripts/assets/slim_refiner.py  ... Refiner の FP32 重みを FP16 化 + 語彙を剪定
#
# どちらも冪等なので、取得済みのアセットに毎回かけても差分は出ない。
#  無効化: NAYUTA_SLIM_ASSETS=0
# ---------------------------------------------------------------------------
if [[ "${NAYUTA_SLIM_ASSETS:-1}" == 1 ]]; then
    # Refiner の軽量化は onnx（Python パッケージ）を使う。素の python3 に無ければ
    # uv（このリポジトリの学習環境）にフォールバックする。
    PY=( "${PYTHON:-python3}" )
    if ! "${PY[@]}" -c 'import onnx' >/dev/null 2>&1; then
        if command -v uv >/dev/null 2>&1 && uv run python3 -c 'import onnx' >/dev/null 2>&1; then
            PY=( uv run python3 )
        else
            echo "error: onnx が入った python3 がありません。" >&2
            echo "       pip install onnx、または uv sync を済ませてください。" >&2
            echo "       （NAYUTA_SLIM_ASSETS=0 で軽量化を省略できます）" >&2
            exit 1
        fi
    fi
    for bundle in "$ASSET_DIR"/dict/*.nv2b; do
        [[ -f "$bundle" ]] || continue
        "${PY[@]}" "$REPO_ROOT/scripts/assets/slim_nv2b.py" "$bundle" || exit 1
        # 行を削ったあとにレイアウトを詰める（v1 のままなら -18 MB）。
        # 読み手は v1 / v2 の両方を読めるので、古い APK から取り出した
        # アセットでもそのまま動く。
        "${PY[@]}" "$REPO_ROOT/scripts/assets/pack_nv2b_v2.py" "$bundle" || exit 1
    done
    if [[ -f "$ASSET_DIR/model/surface_refiner.onnx" && -f "$ASSET_DIR/model/unigram_vocab.tsv" ]]; then
        "${PY[@]}" "$REPO_ROOT/scripts/assets/slim_refiner.py" \
            --onnx "$ASSET_DIR/model/surface_refiner.onnx" \
            --vocab "$ASSET_DIR/model/unigram_vocab.tsv" || exit 1
    fi
else
    echo "==> NAYUTA_SLIM_ASSETS=0: アセットの軽量化を省略します"
fi

echo "==> 展開しました: $ASSET_DIR"
find "$ASSET_DIR/dict" "$ASSET_DIR/model" -type f -printf '    %P\t%s bytes\n' 2>/dev/null | sort
