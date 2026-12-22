#!/usr/bin/env python3
"""Stage 2 のスパン差し替え（`NAYUTA_SPAN_*`）を dev セットで掃引する。

`docs/v2-longtail-improvement.md` §5.4 の校正用ハーネス。`read` / `words` / `ctx` を
持つ語彙分割済み JSONL（`data/dev/valid.jsonl` など）を `nayuta-cli parity` の入力へ
変換し、文単位の完全一致率を config ごとに比べる。

使い方:
    # 既定（出荷 = スパン差し替え無効）と、有効化した動作点を比べる
    uv run python scripts/eval/span_replace_sweep.py \\
        --set data/dev/valid.jsonl --set data/eval/wiki2000.jsonl \\
        --config off:span=0 \\
        --config 'on:'

    # 閾値を振る（既定の動作点は cost_div=2000 / tau_err=0.7 / tau_margin=1.0）
    uv run python scripts/eval/span_replace_sweep.py --set data/eval/sns2000.jsonl \\
        --config off:span=0 --config 't6:tau_err=0.6' --config 'm2:tau_margin=2.0'

`--config` は `label:key=value,...`。`key` は `span` / `tau_err` / `tau_margin` /
`cost_div` / `gamma`（`NAYUTA_SPAN_REPLACE` / `NAYUTA_SPAN_TAU_ERR` /
`NAYUTA_SPAN_TAU_MARGIN` / `NAYUTA_SPAN_COST_DIV` / `NAYUTA_SPAN_GAMMA`）。
最初の config を基準に、改善・改悪した文の内訳も出す。

凍結テストセット（`bench500` / `standard` / `holdout-2026-12` / AJIMEE-200）は
閾値の校正に使わないこと（`docs/v2-longtail-improvement.md` §3）。ただし校正結果が
凍結セットで再現するかは必ず確認する（§10 の実測は、dev の改善が凍結セットでは
有意にならなかった例）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# `--config` のキー → parity 実行時の環境変数
ENV_KEYS = {
    "span": "NAYUTA_SPAN_REPLACE",
    "tau_err": "NAYUTA_SPAN_TAU_ERR",
    "tau_margin": "NAYUTA_SPAN_TAU_MARGIN",
    "cost_div": "NAYUTA_SPAN_COST_DIV",
    "gamma": "NAYUTA_SPAN_GAMMA",
}


def parse_config(spec: str) -> tuple[str, dict[str, float]]:
    """`label:key=value,key=value` を解析する（`baseline` だけ / 空の上書きも許可）。"""
    if ":" not in spec:
        return spec, {}
    label, body = spec.split(":", 1)
    overrides: dict[str, float] = {}
    for pair in body.split(","):
        pair = pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise SystemExit(f"不正な上書き: {pair!r}")
        key, value = pair.split("=", 1)
        key = key.strip()
        if key not in ENV_KEYS:
            raise SystemExit(f"未知のキー: {key!r}（{', '.join(ENV_KEYS)} のいずれか）")
        overrides[key] = float(value)
    return label, overrides


def load_items(path: Path) -> list[dict]:
    """`read` / `words` / `ctx` を持つ JSONL を読む。"""
    items: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path}:{line_number}: {error}") from error
        words = row.get("words") or []
        gold = "".join(surface for _reading, surface in words)
        items.append(
            {
                "read": row["read"],
                "ctx": row.get("ctx", ""),
                "gold": gold,
            }
        )
    if not items:
        raise SystemExit(f"{path}: 空のセット")
    return items


def write_input(items: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps({"reading": item["read"], "context": item["ctx"]}, ensure_ascii=False) + "\n")


def run_parity(cli: str, assets: Path, data: Path, input_path: Path, env_overrides: dict[str, str]) -> list[dict]:
    env = dict(os.environ)
    env.update(env_overrides)
    out = subprocess.run(
        [cli, "parity", "--input", str(input_path), "--assets", str(assets), "--data", str(data)],
        capture_output=True,
        text=True,
        env=env,
        timeout=3600,
    )
    if out.returncode != 0:
        raise SystemExit(f"parity failed: {out.stderr[-1200:]}")
    return [json.loads(line) for line in out.stdout.splitlines() if line.strip().startswith("{")]


def env_value(value: float) -> str:
    """`--config` の値を環境変数の文字列にする。

    `span=0` を `"0.0"` で渡すと `NAYUTA_SPAN_REPLACE` の真偽判定（`0` / `off` /
    `false` / `no` 以外は真）を通らないので、整数値は整数として渡す。
    """
    return str(int(value)) if float(value).is_integer() else repr(float(value))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", default=None, help="`read`/`words`/`ctx` の JSONL（複数指定可）")
    ap.add_argument("--assets", type=Path, default=REPO / "android/app/src/main/assets")
    ap.add_argument("--data", type=Path, default=Path("/tmp/nayuta-sweep-data"))
    ap.add_argument("--cli", default=str(REPO / "target/release/nayuta-cli"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/nayuta-span-sweep"),
                    help="parity 入力と結果を置く作業ディレクトリ")
    ap.add_argument("--ort", default=os.environ.get("ORT_DYLIB_PATH", "/home/ryouta/.local/lib/nayuta/libonnxruntime.so"))
    ap.add_argument("--config", action="append", default=None,
                    help="'label:key=value,...'（複数指定可。先頭を基準に差分を取る）")
    ap.add_argument("--diff", type=int, default=8, help="基準 config との差分を何件まで表示するか")
    args = ap.parse_args()

    cli = Path(args.cli)
    if not cli.exists():
        raise SystemExit(f"{cli} がありません（cargo build --release -p nayuta-cli）")
    sets = [Path(s) for s in (args.set or [str(REPO / "data/dev/valid.jsonl")])]
    configs = [parse_config(spec) for spec in (args.config or ["baseline:span=0"])]
    args.work.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)

    loaded = {path: load_items(path) for path in sets}
    inputs = {}
    for path, items in loaded.items():
        inputs[path] = args.work / f"in_{path.stem}.jsonl"
        write_input(items, inputs[path])

    print(f"== assets={args.assets}")
    print(f"{'config':20s} | " + " | ".join(f"{p.stem:28s}" for p in sets), flush=True)
    baseline_results: dict[Path, list[dict]] = {}
    for position, (label, overrides) in enumerate(configs):
        env_overrides = {ENV_KEYS[key]: env_value(value) for key, value in overrides.items()}
        env_overrides.setdefault("ORT_DYLIB_PATH", args.ort)
        cells: list[str] = []
        for path in sets:
            items = loaded[path]
            rows = run_parity(cli, args.assets, args.data, inputs[path], env_overrides)
            if len(rows) != len(items):
                raise SystemExit(f"{path.stem}: {len(rows)} predictions vs {len(items)} items")
            passed = 0
            for item, row in zip(items, rows):
                item.setdefault("preds", {})[label] = row["best"]
                if row["best"] == item["gold"]:
                    passed += 1
            if position == 0:
                baseline_results[path] = [{"best": row["best"]} for row in rows]
            cells.append(f"{passed:4d}/{len(items)} ({passed / len(items) * 100:5.1f}%)")
            result_path = args.work / f"pred_{path.stem}_{label.replace('/', '_')}.jsonl"
            with open(result_path, "w", encoding="utf-8") as f:
                for item, row in zip(items, rows):
                    f.write(json.dumps({
                        "read": item["read"],
                        "gold": item["gold"],
                        "best": row["best"],
                        "pass": row["best"] == item["gold"],
                        "elapsed_us": row.get("elapsed_us"),
                    }, ensure_ascii=False) + "\n")
        print(f"{label:20s} | " + " | ".join(f"{c:28s}" for c in cells), flush=True)

    # 基準 config との差分（改善 / 改悪）を文単位で出す。
    if len(configs) > 1 and args.diff > 0:
        base_label = configs[0][0]
        for label, _overrides in configs[1:]:
            for path in sets:
                items = loaded[path]
                improved, broken = [], []
                for item in items:
                    preds = item.get("preds", {})
                    if base_label not in preds or label not in preds:
                        continue
                    before = preds[base_label] == item["gold"]
                    after = preds[label] == item["gold"]
                    if before == after:
                        continue
                    (broken if before else improved).append(item)
                if not improved and not broken:
                    continue
                print(f"\n-- {label} vs {base_label} / {path.stem}: 改善 {len(improved)} 件・改悪 {len(broken)} 件")
                for title, rows in (("改善", improved[: args.diff]), ("改悪", broken[: args.diff])):
                    for item in rows:
                        print(f"   [{title}] {item['read']} -> {item['preds'][label]}"
                              f"（正解 {item['gold']}）")


if __name__ == "__main__":
    main()
