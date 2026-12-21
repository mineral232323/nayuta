#!/usr/bin/env python3
"""`.nv2b` の `decode_profile` を差し替えて Stage 1 / Stage 1+2 の精度を測る。

`docs/v2-longtail-improvement.md` §4.2 の再校正を、出荷アセットを壊さずに
試すためのハーネス。アセットのコピーを作り、その中の
`dict/nayuta_v2_p6.nv2b` の `decode_profile` セクション（48 x f64）だけを
書き換えて `nayuta-cli parity` を回す。

入力 JSONL（`parity_<set>_in.jsonl`）は `--bench` 配下の原本データセット
（`ja-ime-bench/sets/<name>.jsonl` または `ajimee/JWTD_v2/v1/evaluation_items.json`）から
`--work` 配下へ自動生成するため、事前の手作業ファイル無しでそのまま再現できる。

使い方:
    # アセットをコピーして用意（初回のみ）
    cp -r android/app/src/main/assets /tmp/assets-tune

    # ベースラインと候補を比較（ja-ime-bench の生セットから自動生成）
    uv run python scripts/eval/decode_profile_sweep.py \
        --assets /tmp/assets-tune \
        --bench .cache/japanese-ime-bench \
        --config baseline \
        --config 'bw200+kata:boundary_weight=200,katakana_t13n_cost=5500,katakana_prob_threshold=0.65,katakana_prob_bonus=1800'

    # AJIMEE（左文脈あり）も含めて Stage 1+2 を測る
    uv run python scripts/eval/decode_profile_sweep.py \
        --assets /tmp/assets-tune --stage2 \
        --sets bench500,standard,holdout-2026-12,ajimee_ctx \
        --config baseline --restore

    # 現在のプロファイルを表示
    uv run python scripts/eval/decode_profile_sweep.py --assets /tmp/assets-tune --show

`standard` / `ajimee*` は別解許容があるため strict と accepted の両方を出す
（`bench500` / `holdout-2026-12` は参照解が 1 つなので両者は一致する）。
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

HEADER = struct.Struct("<4sHHQQII")
SECTION = struct.Struct("<16sQQII")

# `ffi.rs` の `CDecodeParams` / `cdparams_from_profile` と同じ順序
FIELD_NAMES = [
    "beam_size", "max_reading_len", "context_k", "two_pass_top_paths", "unknown_cost",
    "table_mode", "use_boundary", "use_collocation", "two_pass", "use_confidence_gating",
    "char_length_scaling", "apply_pos_weight", "distance_decay", "mozc_scale", "word_cost_scale",
    "word_cost_transform", "span_cost_saturate", "span_cost_deadband", "boundary_weight",
    "semantic_scale", "colloc_scale", "conf_tau", "prior_grace", "prior_decay", "sem_nonneg",
    "len_scale_mode", "punct_hard_boundary", "katakana_noun_id", "katakana_t13n_cost",
    "numeral_t13n_cost", "numeral_noun_id", "single_char_cost_floor", "protect_unindexed_margin",
    "dominant_mozc_margin", "colloc_transform", "colloc_cap", "tail_pred_weight",
    "far_right_weight", "content_right_window", "tie_orthographic_variants", "left_zero_sem_boost",
    "pass2_reselect_pos0", "pass2_reselect_all", "sem_nonneg_mode", "case_slot_collocation",
    "homophone_residual_scale", "katakana_prob_threshold", "katakana_prob_bonus",
]

BUNDLE = "dict/nayuta_v2_p6.nv2b"


def kata2hira(text: str) -> str:
    """全角カタカナ（`ァ..=ヶ`・`ヴ`）をひらがなへ写す（AJIMEE 入力用）。"""
    return "".join(
        chr(ord(ch) - 0x60) if 0x30A1 <= ord(ch) <= 0x30F6 else ch for ch in text
    )


def sections(path: Path) -> dict[str, tuple[int, int, int]]:
    with open(path, "rb") as f:
        magic, _ver, _flags, _total, sec_off, n_sec, _ = HEADER.unpack(f.read(HEADER.size))
        if magic != b"NV2B":
            raise SystemExit(f"unexpected magic {magic!r} in {path}")
        f.seek(sec_off)
        out = {}
        for _ in range(n_sec):
            raw, off, length, elem, _ = SECTION.unpack(f.read(SECTION.size))
            out[raw.split(b"\x00", 1)[0].decode()] = (off, length, elem)
    return out


def read_profile(path: Path) -> list[float]:
    with open(path, "rb") as f:
        off, length, elem = sections(path)["decode_profile"]
        f.seek(off)
        return list(struct.unpack(f"<{length // elem}d", f.read(length)))


def write_profile(path: Path, values: list[float]) -> None:
    with open(path, "r+b") as f:
        off, length, elem = sections(path)["decode_profile"]
        if len(values) * elem != length:
            raise SystemExit(f"profile size mismatch: {len(values)} values vs {length} bytes")
        f.seek(off)
        f.write(struct.pack(f"<{len(values)}d", *values))


def patch(path: Path, overrides: dict[str, float]) -> list[float]:
    values = read_profile(path)
    for name, value in overrides.items():
        try:
            idx = FIELD_NAMES.index(name)
        except ValueError:
            raise SystemExit(f"unknown decode_profile field: {name}") from None
        values[idx] = float(value)
    write_profile(path, values)
    return values


def parse_config(spec: str) -> tuple[str, dict[str, float]]:
    """`label:key=value,key=value` を解析する（`baseline` は空の上書き）。"""
    if spec == "baseline":
        return "baseline", {}
    if ":" not in spec:
        raise SystemExit(f"--config は 'label:key=value,...' か 'baseline': {spec!r}")
    label, body = spec.split(":", 1)
    overrides: dict[str, float] = {}
    for pair in body.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise SystemExit(f"不正な上書き: {pair!r}")
        key, value = pair.split("=", 1)
        overrides[key.strip()] = float(value)
    return label, overrides


def resolve_dataset_path(bench: Path, name: str) -> Path:
    """`bench` 配下から対象データセットの原本ファイルを探す。"""
    if name in ("ajimee", "ajimee_ctx"):
        candidates = [
            bench / "ajimee" / "JWTD_v2" / "v1" / "evaluation_items.json",
            bench / "JWTD_v2" / "v1" / "evaluation_items.json",
        ]
    else:
        candidates = [
            bench / "ja-ime-bench" / "sets" / f"{name}.jsonl",
            bench / "sets" / f"{name}.jsonl",
            bench / f"{name}.jsonl",
        ]
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise SystemExit(f"データセット {name!r} が見つかりません（探索先: {tried}）")


def load_dataset(bench: Path, name: str) -> tuple[list[dict[str, str]], list[list[str]]]:
    """原本データセットから `nayuta-cli parity` 用入力列と参照解リストを作る。"""
    path = resolve_dataset_path(bench, name)
    if name in ("ajimee", "ajimee_ctx"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        use_ctx = name == "ajimee_ctx"
        inputs = [
            {
                "reading": kata2hira(item["input"]),
                "context": item.get("context_text", "") if use_ctx else "",
            }
            for item in raw
        ]
        expected = [list(item["expected_output"]) for item in raw]
        return inputs, expected

    inputs = []
    expected = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        inputs.append({"reading": row["reading"], "context": row.get("context", "")})
        exp = row["expected"]
        expected.append(list(exp) if isinstance(exp, list) else [exp])
    return inputs, expected


def load_expected(bench: Path, name: str) -> list[list[str]]:
    """既存呼び出し互換: 参照解リストだけを返す。"""
    return load_dataset(bench, name)[1]


def write_parity_input(inputs: list[dict[str, str]], path: Path) -> Path:
    """`nayuta-cli parity --input` 用の JSONL を書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in inputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def run_parity(
    cli: str,
    assets: Path,
    input_path: Path,
    data: Path,
    name: str,
    stage2: bool,
    ort: str,
) -> list[dict]:
    env = dict(os.environ)
    env["ORT_DYLIB_PATH"] = ort
    env["NAYUTA_SURFACE_REFINER"] = "1" if stage2 else "0"
    out = subprocess.run(
        [cli, "parity", "--input", str(input_path), "--assets", str(assets), "--data", str(data)],
        capture_output=True, text=True, env=env, timeout=1800,
    )
    if out.returncode != 0:
        raise SystemExit(f"parity failed for {name}: {out.stderr[-800:]}")
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip().startswith("{")]


def default_ort_path() -> str:
    return os.environ.get(
        "ORT_DYLIB_PATH",
        str(Path.home() / ".local/lib/nayuta/libonnxruntime.so"),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, default=REPO / "android/app/src/main/assets",
                    help="アセットのコピー先（出荷アセットを直接書き換えないこと）")
    ap.add_argument("--bench", type=Path, default=REPO / ".cache/japanese-ime-bench",
                    help="ja-ime-bench / ajimee を置いたディレクトリ")
    ap.add_argument("--work", type=Path, default=Path("/tmp/nayuta-profile-sweep"),
                    help="生成した parity 入力 JSONL を置く作業ディレクトリ")
    ap.add_argument("--data", type=Path, default=Path("/tmp/nayuta-bench-data"))
    ap.add_argument("--cli", default=str(REPO / "target/release/nayuta-cli"))
    ap.add_argument("--ort", default=default_ort_path())
    ap.add_argument("--sets", default="bench500,standard,holdout-2026-12",
                    help="カンマ区切りのセット名（ajimee / ajimee_ctx も指定可）")
    ap.add_argument("--config", action="append", default=None,
                    help="'label:key=value,...' か 'baseline'（複数指定可）")
    ap.add_argument("--stage2", action="store_true", help="Stage 1+2 を測る（既定は Stage 1 単体）")
    ap.add_argument("--restore", action="store_true", help="計測後に元のプロファイルへ戻す")
    ap.add_argument("--prepare-only", action="store_true",
                    help="parity 入力 JSONL の生成だけ行って終了")
    ap.add_argument("--show", action="store_true", help="現在のプロファイルを表示して終了")
    args = ap.parse_args()

    bundle = args.assets / BUNDLE
    if args.show:
        if not bundle.exists():
            raise SystemExit(f"{bundle} がありません（cp -r android/app/src/main/assets でコピーを作る）")
        values = read_profile(bundle)
        for idx, (name, value) in enumerate(zip(FIELD_NAMES, values)):
            print(f"[{idx:2d}] {name:28s} = {value}")
        return

    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    input_paths: dict[str, Path] = {}
    expected: dict[str, list[list[str]]] = {}
    for name in sets:
        rows, refs = load_dataset(args.bench, name)
        input_paths[name] = write_parity_input(rows, args.work / f"parity_{name}_in.jsonl")
        expected[name] = refs

    if args.prepare_only:
        for name in sets:
            print(f"prepared: {input_paths[name]} ({len(expected[name])} items)")
        return

    if not bundle.exists():
        raise SystemExit(f"{bundle} がありません（cp -r android/app/src/main/assets でコピーを作る）")
    if not Path(args.cli).exists():
        raise SystemExit(f"{args.cli} がありません（cargo build --release -p nayuta-cli）")
    args.data.mkdir(parents=True, exist_ok=True)

    configs = [parse_config(spec) for spec in (args.config or ["baseline"])]
    original = read_profile(bundle)

    stage = "Stage 1+2" if args.stage2 else "Stage 1"
    print(f"== {stage} / assets={args.assets}")
    print(f"{'config':24s} | " + " | ".join(f"{s:24s}" for s in sets), flush=True)
    completed = False
    try:
        for label, overrides in configs:
            write_profile(bundle, list(original))
            if overrides:
                patch(bundle, overrides)
            cells = []
            for name in sets:
                rows = run_parity(
                    args.cli, args.assets, input_paths[name], args.data, name, args.stage2, args.ort
                )
                refs = expected[name]
                if len(rows) != len(refs):
                    raise SystemExit(f"{name}: {len(rows)} predictions vs {len(refs)} items")
                strict = sum(1 for row, ref in zip(rows, refs) if row["best"] == ref[0])
                accepted = sum(1 for row, ref in zip(rows, refs) if row["best"] in ref)
                cells.append(f"{strict:3d}/{len(refs)} ({strict/len(refs)*100:4.1f}%)"
                             f"{'' if strict == accepted else f' / acc {accepted/len(refs)*100:4.1f}%'}")
            print(f"{label:24s} | " + " | ".join(f"{c:24s}" for c in cells), flush=True)
        completed = True
    finally:
        # 途中中断・エラー時、および --restore 指定時は必ず元のプロファイルへ戻す。
        if args.restore or not completed:
            write_profile(bundle, list(original))
            if args.restore and completed:
                print("restored decode_profile")


if __name__ == "__main__":
    main()
