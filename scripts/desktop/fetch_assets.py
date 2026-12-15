#!/usr/bin/env python3
"""Desktop（v1 Rust エンジン）用の共通アセットを揃える。

`crates/nayuta-engine` は `<assets>/dict/*` と `<assets>/model/*` を直接読むので、
Linux / Windows のどちらでも同じ 7 ファイルが同じ内容で並ぶ必要がある。このスクリプトは
Python 3 標準ライブラリだけで、その 7 ファイルを取得・検証・配置する。

取得元:
  1. `Mineral232323/nayuta-assets` の各タグ（Android 側の scripts/android/fetch_assets.sh と
     同じ sha256 を固定値として持つ）
       v6                       → dict/lexicon.ndict, dict/bigram.bin
       model-v6-rerank          → model/scorer.onnx
       model-surface-refiner-v7-70m → model/surface_refiner.onnx, model/unigram_vocab.tsv
  2. モノレポ内 `android/app/src/main/assets/` の english.tsv / vocab.txt（ローカルにある場合）
  3. 2 が無い場合（CI のクリーンチェックアウト等）は `mineral232323/nayuta` のベースリリース
     APK から assets/dict/english.tsv と assets/model/vocab.txt だけを抜き出す

使い方:
  python3 scripts/desktop/fetch_assets.py
  python3 scripts/desktop/fetch_assets.py --out /tmp/assets --skip-refiner
  NAYUTA_BASE_APK_TAG=v0.2.4-pre python3 scripts/desktop/fetch_assets.py --no-local-android
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Collection
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "assets"

# APK の中間キャッシュ。scripts/android/fetch_assets.sh と同じ場所を使い回す。
APK_CACHE_DIR = REPO_ROOT / ".cache" / "release"

# アセット配布リポジトリ（Android 側と共通）
ASSETS_REPO = os.environ.get("NAYUTA_ASSETS_REPO", "Mineral232323/nayuta-assets")
DICT_TAG = os.environ.get("NAYUTA_ASSETS_TAG", "v6")
SCORER_REPO = os.environ.get("NAYUTA_SCORER_REPO", ASSETS_REPO)
SCORER_TAG = os.environ.get("NAYUTA_SCORER_TAG", "model-v6-rerank")
REFINER_REPO = os.environ.get("NAYUTA_REFINER_REPO", ASSETS_REPO)
REFINER_TAG = os.environ.get("NAYUTA_REFINER_TAG", "model-surface-refiner-v7-70m")

# 固定 sha256（scripts/android/fetch_assets.sh と一致させること）
LEXICON_SHA256 = os.environ.get(
    "NAYUTA_LEXICON_SHA256",
    "e52bdbb6911e9a8fa57ec3d1d3e8cd311f67ba1e313ee23c65faef7930d93257",
)
BIGRAM_SHA256 = os.environ.get(
    "NAYUTA_BIGRAM_SHA256",
    "ffd26dfc5f8d0e6f5091fd2365f6cd547d3049215299fd28608f4cafd953fa26",
)
SCORER_SHA256 = os.environ.get(
    "NAYUTA_SCORER_SHA256",
    "f739138d551ca6803753d805a63d8a2f65a25f9eb7e93aabcaf1d550427d6e52",
)
REFINER_SHA256 = os.environ.get(
    "NAYUTA_REFINER_SHA256",
    "0bdacc16566d7920e079ef93c20b883752243f281db7d2edf644ff860bc6cf95",
)
UNIGRAM_SHA256 = os.environ.get(
    "NAYUTA_UNIGRAM_VOCAB_SHA256",
    "7ab45a751ef2f15ff1aae004b53de86030b037cc481d81b8ff06aae8cf3dcee0",
)
# english.tsv / vocab.txt は Android のビルド成果物由来で世代が動くため既定は未固定。
# 固定したい環境では環境変数で上書きする。
ENGLISH_SHA256 = os.environ.get("NAYUTA_ENGLISH_SHA256", "")
VOCAB_SHA256 = os.environ.get("NAYUTA_VOCAB_SHA256", "")

# english.tsv / vocab.txt がローカルに無いときの取り出し元 APK
BASE_APK_REPO = os.environ.get("NAYUTA_BASE_APK_REPO", "mineral232323/nayuta")
BASE_APK_TAG = os.environ.get("NAYUTA_BASE_APK_TAG", "v0.2.5-pre")

DOWNLOAD_ATTEMPTS = 3
TIMEOUT_SECONDS = 120
CHUNK = 1 << 20
USER_AGENT = "nayuta-desktop-fetch-assets/1"


class FetchError(RuntimeError):
    """取得・検証に失敗した（リトライしても回復しなかった）。"""


def log(message: str) -> None:
    print(message, flush=True)


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr, flush=True)


def use_utf8_stdio() -> None:
    """標準出力・標準エラーを UTF-8 にする。

    Windows の既定エンコーディング（cp1252 など）だと、日本語のメッセージを
    出した時点で `UnicodeEncodeError: 'charmap' codec ...` になり、
    GitHub Actions の windows ランナーで落ちる。`--help` の本文にも日本語が
    入るので、引数解析より前に呼ぶ。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_matches(
    path: Path, expected_sha256: str, also_ok: Collection[str] = ()
) -> bool:
    """配置先に既に正しいファイルがあるか（sha256 未固定ならサイズだけで判定）。

    `also_ok` には「軽量化後の sha256」を渡す。取得直後に
    `scripts/assets/slim_refiner.py` が ONNX と語彙を書き換えるため、
    上流の sha256 とは一致しなくなる。`slim_assets.json` に残した値を
    受け入れることで、毎回ダウンロードし直さずに済む。
    """
    if not path.is_file():
        return False
    if not expected_sha256:
        return path.stat().st_size > 0
    actual = sha256_file(path)
    return actual == expected_sha256 or actual in also_ok


SLIM_STATE_NAME = "slim_assets.json"


def load_slim_state(out: Path) -> dict[str, str]:
    path = out / SLIM_STATE_NAME
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def save_slim_state(out: Path, state: dict[str, str]) -> None:
    path = out / SLIM_STATE_NAME
    write_atomic(path, json.dumps(state, indent=2, sort_keys=True).encode("utf-8"))


def slim_assets(out: Path, rels: Collection[str]) -> dict[str, str]:
    """`rels` の ONNX と語彙を軽量化し、軽量化後の sha256 を返す。"""
    if os.environ.get("NAYUTA_SLIM_ASSETS", "1") != "1":
        log("==> NAYUTA_SLIM_ASSETS=0: アセットの軽量化を省略します")
        return {}
    script = REPO_ROOT / "scripts" / "assets" / "slim_refiner.py"
    onnx = out / "model/surface_refiner.onnx"
    vocab = out / "model/unigram_vocab.tsv"
    if "model/surface_refiner.onnx" not in rels or not onnx.is_file() or not vocab.is_file():
        return {}
    # Windows の子プロセスは既定で cp1252 の stdout になり、日本語のログで落ちる。
    # 子側でも UTF-8 に付け替えているが、環境変数でも固定しておく。
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    result = subprocess.run(
        [sys.executable, str(script), "--onnx", str(onnx), "--vocab", str(vocab)],
        check=False,
        env=env,
    )
    if result.returncode != 0:
        raise FetchError(
            "Refiner の軽量化に失敗しました"
            "（python3 の onnx が必要です: pip install onnx）"
        )
    return {
        "model/surface_refiner.onnx": sha256_file(onnx),
        "model/unigram_vocab.tsv": sha256_file(vocab),
    }


def release_url(repo: str, tag: str, name: str) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{name}"


def download_once(url: str, dest: Path) -> None:
    """`dest` へ書き込む。失敗時は例外を投げ、呼び出し側が .part を消す。"""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        with dest.open("wb") as handle:
            shutil.copyfileobj(response, handle, CHUNK)


def fetch(
    url: str,
    dest: Path,
    expected_sha256: str = "",
    force: bool = False,
    slim_sha256: str = "",
) -> None:
    """URL を `dest` に落とす。

    - 既に期待 sha256 と一致するファイルがあれば何もしない（再ダウンロードしない）
    - 一時ファイルへ書いて sha256 を検証してから os.replace で原子的に差し替える
    - 3 回までリトライする
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and file_matches(dest, expected_sha256, {slim_sha256} - {""}):
        log(f"==> 取得済み: {dest}")
        return

    part = dest.with_name(f"{dest.name}.part")
    last_error: Exception | None = None
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        log(f"==> 取得中: {url} ({attempt}/{DOWNLOAD_ATTEMPTS})")
        try:
            download_once(url, part)
            actual = sha256_file(part)
            if expected_sha256 and actual != expected_sha256:
                raise FetchError(
                    f"{dest.name} の sha256 が一致しません "
                    f"(expected {expected_sha256}, got {actual})"
                )
            # 途中で落ちたファイルを残さないよう、検証を通ってから差し替える
            os.replace(part, dest)
            log(f"    {dest.name} sha256={actual}")
            return
        except (FetchError, urllib.error.URLError, OSError, ValueError) as error:
            last_error = error
            part.unlink(missing_ok=True)
            if attempt < DOWNLOAD_ATTEMPTS:
                warn(f"{dest.name}: {error} — リトライします")
                time.sleep(attempt * 2)
    raise FetchError(f"{url} を取得できませんでした: {last_error}")


def write_atomic(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.part")
    with part.open("wb") as handle:
        handle.write(data)
    os.replace(part, dest)


# ---------------------------------------------------------------------------
# アセットの軽量化（再学習なし・Android と共通のスクリプト）
#
# `scripts/assets/slim_refiner.py` が Refiner の FP32 重みを FP16 化し、語彙を
# 剪定する。上流の sha256 とは一致しなくなるので、軽量化後の sha256 を
# `slim_assets.json` に残し、次回以降はそれも「正しいファイル」として扱う。
#  無効化: NAYUTA_SLIM_ASSETS=0
# ---------------------------------------------------------------------------

# (リポジトリ, タグ, リリース上のファイル名, 配置先の相対パス, 期待 sha256)
ASSET_FILES: list[tuple[str, str, str, str, str]] = [
    (ASSETS_REPO, DICT_TAG, "lexicon.ndict", "dict/lexicon.ndict", LEXICON_SHA256),
    (ASSETS_REPO, DICT_TAG, "bigram.bin", "dict/bigram.bin", BIGRAM_SHA256),
    (SCORER_REPO, SCORER_TAG, "scorer.onnx", "model/scorer.onnx", SCORER_SHA256),
]
REFINER_FILES: list[tuple[str, str, str, str, str]] = [
    (
        REFINER_REPO,
        REFINER_TAG,
        "surface_refiner.onnx",
        "model/surface_refiner.onnx",
        REFINER_SHA256,
    ),
    (
        REFINER_REPO,
        REFINER_TAG,
        "unigram_vocab.tsv",
        "model/unigram_vocab.tsv",
        UNIGRAM_SHA256,
    ),
]

# Android の assets からコピーするファイル（相対パスは android 側と Desktop 側で同じ）
LOCAL_ANDROID_FILES: list[tuple[str, str]] = [
    ("dict/english.tsv", ENGLISH_SHA256),
    ("model/vocab.txt", VOCAB_SHA256),
]
ANDROID_ASSETS_DIR = REPO_ROOT / "android" / "app" / "src" / "main" / "assets"

# APK 内のエントリ名候補（aapt が .gz を解凍した形と、圧縮されたままの形の両方を試す）
APK_MEMBERS: dict[str, list[str]] = {
    "dict/english.tsv": ["assets/dict/english.tsv", "assets/dict/english.tsv.gz"],
    "model/vocab.txt": ["assets/model/vocab.txt", "assets/model/vocab.txt.gz"],
}


def apk_name_candidates(tag: str) -> list[str]:
    """APK のファイル名候補（release 署名を優先し、debug 署名時代の旧形式も後方互換で試す）。"""
    base_new = tag[1:] if tag.startswith("v") else tag
    if base_new.endswith("-pre"):
        base_new = base_new[: -len("-pre")]
    base_old = tag[: -len("-pre")] if tag.endswith("-pre") else tag
    names: list[str] = []
    for flavor in ("release", "debug"):
        for base in (base_new, base_old):
            name = f"nayuta-{base}-{flavor}.apk"
            if name not in names:
                names.append(name)
    return names


def find_base_apk() -> Path:
    """english.tsv / vocab.txt を取り出すための APK を用意する（キャッシュ優先）。"""
    APK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    candidates = apk_name_candidates(BASE_APK_TAG)
    for name in candidates:
        cached = APK_CACHE_DIR / name
        if zipfile.is_zipfile(cached):
            log(f"==> APK は取得済み: {cached}")
            return cached
    errors: list[str] = []
    for name in candidates:
        cached = APK_CACHE_DIR / name
        try:
            fetch(release_url(BASE_APK_REPO, BASE_APK_TAG, name), cached)
        except FetchError as error:
            errors.append(str(error))
            continue
        if not zipfile.is_zipfile(cached):
            cached.unlink(missing_ok=True)
            errors.append(f"{name}: zip ではありません")
            continue
        return cached
    raise FetchError(
        f"タグ {BASE_APK_TAG} の APK が見つかりません（{BASE_APK_REPO}）: "
        + "; ".join(errors)
    )


def extract_from_apk(
    apk: Path, out: Path, wanted: list[tuple[str, str]], force: bool = False
) -> None:
    """APK から `wanted`（配置先の相対パス, 期待 sha256）だけを取り出す。"""
    with zipfile.ZipFile(apk) as archive:
        members = set(archive.namelist())
        for rel, expected_sha256 in wanted:
            dest = out / rel
            if not force and file_matches(dest, expected_sha256):
                log(f"==> 配置済み: {dest}")
                continue
            for member in APK_MEMBERS.get(rel, [f"assets/{rel}"]):
                if member not in members:
                    continue
                log(f"==> APK から抽出中: {member} -> {dest}")
                data = archive.read(member)
                if member.endswith(".gz"):
                    data = gzip.decompress(data)
                if expected_sha256:
                    actual = hashlib.sha256(data).hexdigest()
                    if actual != expected_sha256:
                        raise FetchError(
                            f"{rel} の sha256 が一致しません "
                            f"(expected {expected_sha256}, got {actual})"
                        )
                write_atomic(dest, data)
                break
            else:
                raise FetchError(f"{apk.name} に {rel} が見つかりません")


def copy_local_android(out: Path, force: bool = False) -> list[tuple[str, str]]:
    """モノレポ内の Android assets からコピーする。コピーできなかった分を返す。"""
    missing: list[tuple[str, str]] = []
    for rel, expected_sha256 in LOCAL_ANDROID_FILES:
        source = ANDROID_ASSETS_DIR / rel
        dest = out / rel
        if not source.is_file():
            missing.append((rel, expected_sha256))
            continue
        if not force and file_matches(dest, expected_sha256):
            log(f"==> 配置済み: {dest}")
            continue
        if expected_sha256:
            actual = sha256_file(source)
            if actual != expected_sha256:
                raise FetchError(
                    f"{rel} の sha256 が一致しません "
                    f"(expected {expected_sha256}, got {actual})"
                )
        log(f"==> ローカルからコピー中: {source} -> {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(f"{dest.name}.part")
        shutil.copy2(source, part)
        os.replace(part, dest)
    return missing


def verify_out(
    out: Path, skip_refiner: bool, slim_state: dict[str, str] | None = None
) -> list[Path]:
    """最終状態を検証して、揃っているファイルを返す。"""
    required = [(rel, sha) for _repo, _tag, _name, rel, sha in ASSET_FILES]
    if not skip_refiner:
        required += [(rel, sha) for _repo, _tag, _name, rel, sha in REFINER_FILES]
    required += LOCAL_ANDROID_FILES

    ok: list[Path] = []
    problems: list[str] = []
    for rel, expected_sha256 in required:
        dest = out / rel
        if not dest.is_file():
            problems.append(f"{rel}: ありません")
            continue
        actual = sha256_file(dest)
        slim_sha = (slim_state or {}).get(rel, "")
        if expected_sha256 and actual != expected_sha256 and actual != slim_sha:
            problems.append(f"{rel}: sha256 不一致 (expected {expected_sha256}, got {actual})")
            continue
        ok.append(dest)
    if problems:
        raise FetchError("アセットが揃っていません:\n  " + "\n  ".join(problems))
    return ok


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Desktop（v1 Rust エンジン）用の共通アセットを揃える",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"出力先ディレクトリ（既定: {DEFAULT_OUT}）",
    )
    parser.add_argument(
        "--no-local-android",
        action="store_true",
        help="android/app/src/main/assets からのコピーを行わず、APK から抜き出す",
    )
    parser.add_argument(
        "--skip-refiner",
        action="store_true",
        default=os.environ.get("NAYUTA_SURFACE_REFINER", "1") == "0",
        help="2 段目 表記 Refiner（surface_refiner.onnx / unigram_vocab.tsv）を取得しない",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="配置先に正しいファイルがあっても再ダウンロードする",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    use_utf8_stdio()
    args = parse_args(argv)
    out: Path = args.out.expanduser().resolve()
    log(f"==> 出力先: {out}")

    slim_state = load_slim_state(out)
    targets = list(ASSET_FILES)
    if not args.skip_refiner:
        targets += REFINER_FILES
    else:
        log("==> --skip-refiner: 2 段目 表記 Refiner は取得しません")

    try:
        for repo, tag, name, rel, expected_sha256 in targets:
            fetch(
                release_url(repo, tag, name),
                out / rel,
                expected_sha256,
                force=args.force,
                slim_sha256=slim_state.get(rel, ""),
            )

        # english.tsv / vocab.txt はローカルの Android assets を優先し、
        # 無い場合だけベースリリース APK から抜き出す。
        needs: list[tuple[str, str]]
        if args.no_local_android:
            needs = [
                (rel, sha)
                for rel, sha in LOCAL_ANDROID_FILES
                if args.force or not file_matches(out / rel, sha)
            ]
        else:
            needs = copy_local_android(out, force=args.force)
        if needs:
            log("==> ローカルに Android assets が無いためベースリリース APK を使います")
            extract_from_apk(find_base_apk(), out, needs, force=args.force)

        files = verify_out(out, args.skip_refiner, slim_state)
        if not args.skip_refiner:
            slim_state.update(
                slim_assets(out, [rel for _repo, _tag, _name, rel, _sha in REFINER_FILES])
            )
            if slim_state:
                save_slim_state(out, slim_state)
    except FetchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    log("==> アセットが揃いました:")
    for path in sorted(files):
        size = path.stat().st_size
        log(f"    {path.relative_to(out).as_posix()}\t{size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
