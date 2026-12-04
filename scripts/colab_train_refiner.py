#!/usr/bin/env python3
"""Google Colab（GPU）上で Phase 2 Refiner の学習・蒸留・ONNX 化・評価を一気通貫で実行する。

想定実行手順（ローカルから ``colab`` CLI 経由）:
    colab new --gpu L4 -s nayuta-refiner
    colab exec -s nayuta-refiner -f scripts/colab_train_refiner.py

    # 完了後に生成物を回収し、必ず VM を停止する
    colab download -s nayuta-refiner /content/drive/MyDrive/nayuta-refiner-v1/refiner_pretrained-1l_int8.onnx logs/refiner/refiner_int8.onnx
    colab download -s nayuta-refiner /content/drive/MyDrive/nayuta-refiner-v1/eval_pretrained-1l_int8.json logs/refiner/eval_pretrained-1l_int8.json
    colab stop -s nayuta-refiner

出力先は ``--out-dir`` で指定する。省略時は Google Drive がマウント済み
（``/content/drive/MyDrive`` が存在する）なら ``/content/drive/MyDrive/nayuta-refiner-v1``、
無ければ ``<repo-root>/logs/refiner`` にフォールバックする。Drive 上に置くと VM が
切断されても生成物が残る。

すべてのステップは出力ファイルが存在すればスキップする（冪等・途中再開可能）。

パイプライン（設計書 §6）:
    1. 学習コーパス準備（Wikipedia + kokkai_speech。既存 ``data/train_corpus.jsonl`` や
       Drive 上のキャッシュがあれば再利用）
    2. 評価セット 4 種・1 段目アセット（``lexicon.ndict`` / ``bigram.bin`` /
       ``scorer.onnx`` / ``vocab.txt`` + 任意で ``surface_reranker.onnx``）の確保
    3. ``build_refiner_data.py`` で学習データ生成（既定 ``--limit 80000``）
    4. ``teacher-12l`` 学習 + 評価（``--refiner-ckpt`` で精度上限を測定）
    5. 生徒 ``pretrained-1l`` / ``pretrained-2l`` をオンライン蒸留で学習
    6. 両生徒の ONNX 書き出し・ int8 量子化
    7. 両生徒の 6 条件評価（Phase 1 ONNX があれば自動検出して併用比較も実行）
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# scripts/colab_train_surface.py の実装（Drive 判定・Wikipedia/kokkai 取得）を再利用する
import colab_train_surface as base  # noqa: E402

DRIVE_ROOT = "/content/drive/MyDrive"
DRIVE_OUT_DIRNAME = "nayuta-refiner-v1"
DEFAULT_STUDENT_ARCHS = "pretrained-1l,pretrained-2l"

# 教師（12 層事前学習 char-BERT）の fine-tune 設定
TEACHER_HP = {"lr": "3e-5", "epochs": 2, "batch_sentences": 16, "grad_accum": 2}
# 生徒（事前学習層切り出し）の蒸留学習設定。埋め込みが学習済みなので小さめの lr で足りる
PRETRAINED_STUDENT_HP = {"lr": "5e-5", "epochs": 3, "batch_sentences": 16, "grad_accum": 2}
# オンライン蒸留の重み（教師を同一バッチに no_grad で走らせる）
DISTILL_HP = {
    "cand_kl": "0.5",
    "cand_mse": "0.3",
    "err": "0.5",
    "temp": "2.0",
}
LAYER_SELECT = "first"  # 2 層生徒は連続層 [0, 1]（Phase 1 の [0, 11] の反省）

EVAL_FILES = [
    "data/eval/wiki2000.jsonl",
    "data/eval/sns2000.jsonl",
    "data/eval/head_prior_wrong.jsonl",
    "data/eval/suru_amb.jsonl",
]


def resolve_out_dir(root: str, explicit: str) -> str:
    """生成物の保存先を決める（Drive があれば Drive、無ければリポジトリ内）。"""
    if explicit:
        return os.path.abspath(explicit)
    if os.path.isdir(DRIVE_ROOT):
        return os.path.join(DRIVE_ROOT, DRIVE_OUT_DIRNAME)
    return os.path.join(root, "logs/refiner")


def run(cmd: list[str], cwd: str) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def ensure_assets(root: str) -> None:
    """1 段目アセット（辞書 + ONNX + 語彙）を確保する。"""
    scorer = os.path.join(root, "android/app/src/main/assets/model/scorer.onnx")
    lex = os.path.join(root, "android/app/src/main/assets/dict/lexicon.ndict")
    if not (os.path.exists(scorer) and os.path.exists(lex)):
        run(["bash", "scripts/android/fetch_assets.sh"], cwd=root)


def ensure_eval_sets(root: str) -> None:
    """4 評価セットを生成する（既存ならスキップ）。"""
    missing = [p for p in EVAL_FILES if not os.path.exists(os.path.join(root, p))]
    if not missing:
        print("[skip] 評価セットは揃っています", flush=True)
        return

    py = sys.executable
    wiki_eval_pq = base.ensure_wiki_shard(root, 14)
    if not os.path.exists(os.path.join(root, "data/eval/wiki2000.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki", "--glob", wiki_eval_pq,
                "--out", "data/eval/wiki2000.jsonl",
                "--n", "2000", "--seed", "42", "--pool-factor", "5",
            ],
            cwd=root,
        )

    sns_eval_gz = os.path.join(root, "data/corpus/sns/sns_eval_raw.jsonl.gz")
    base.ensure_kokkai_sentences(sns_eval_gz, [0], target=10000)
    if not os.path.exists(os.path.join(root, "data/eval/sns2000.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "sns", "--glob", sns_eval_gz,
                "--exclude-jsonl", "data/eval/wiki2000.jsonl",
                "--out", "data/eval/sns2000.jsonl",
                "--n", "2000", "--seed", "42", "--pool-factor", "3",
            ],
            cwd=root,
        )

    if not os.path.exists(os.path.join(root, "data/eval/head_prior_wrong.jsonl")):
        run(
            [
                py, "-m", "train.make_head_eval",
                "--lexicon", "android/app/src/main/assets/dict/lexicon.ndict",
                "--out", "data/eval/head_prior_wrong.jsonl",
            ],
            cwd=root,
        )

    if not os.path.exists(os.path.join(root, "data/eval/suru_amb.jsonl")):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki", "--glob", wiki_eval_pq,
                "--exclude-jsonl", "data/eval/wiki2000.jsonl",
                "--out", "data/eval/_wiki_suru_pool.jsonl",
                "--n", "25000", "--seed", "123", "--pool-factor", "1",
            ],
            cwd=root,
        )
        run(
            [
                py, "-m", "train.make_suru_eval",
                "--input", "data/eval/_wiki_suru_pool.jsonl",
                "--lexicon", "android/app/src/main/assets/dict/lexicon.ndict",
                "--out", "data/eval/suru_amb.jsonl",
                "--limit", "300",
            ],
            cwd=root,
        )
        pool = os.path.join(root, "data/eval/_wiki_suru_pool.jsonl")
        if os.path.exists(pool):
            os.remove(pool)


def ensure_train_corpus(
    root: str, out_dir: str, wiki_n: int, sns_n: int
) -> str:
    """Refiner 学習用コーパス（``read`` / ``words`` / ``ctx``）のパスを返す。

    優先順位: リポジトリ既存の ``data/train_corpus.jsonl`` → Drive/out_dir 上のキャッシュ →
    新規生成（Wikipedia shard 0 + kokkai rg 1..3）。
    """
    repo_corpus = os.path.join(root, "data/train_corpus.jsonl")
    if os.path.exists(repo_corpus):
        print(f"[skip] 既存コーパスを使用: {repo_corpus}", flush=True)
        return repo_corpus
    cached = os.path.join(out_dir, "train_corpus.jsonl")
    if os.path.exists(cached):
        print(f"[skip] 既存コーパスを使用: {cached}", flush=True)
        return cached

    py = sys.executable
    eval_exclude = ",".join(EVAL_FILES)
    wiki_pq = base.ensure_wiki_shard(root, 0)
    wiki_src = os.path.join(out_dir, "src_wiki_train.jsonl")
    if not os.path.exists(wiki_src):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "wiki", "--glob", wiki_pq,
                "--exclude-jsonl", eval_exclude,
                "--out", wiki_src,
                "--n", str(wiki_n), "--seed", "101", "--pool-factor", "1",
            ],
            cwd=root,
        )

    sns_gz = os.path.join(root, "data/corpus/sns/sns_train_raw.jsonl.gz")
    base.ensure_kokkai_sentences(sns_gz, [1, 2, 3], target=max(sns_n * 2, 40000))
    sns_src = os.path.join(out_dir, "src_sns_train.jsonl")
    if not os.path.exists(sns_src):
        run(
            [
                py, "-m", "train.make_eval_set",
                "--domain", "sns", "--glob", sns_gz,
                "--exclude-jsonl", eval_exclude,
                "--out", sns_src,
                "--n", str(sns_n), "--seed", "102", "--pool-factor", "1",
            ],
            cwd=root,
        )

    # 2 つのソースを 1 本にまとめる（build_refiner_data は複数入力をそのまま受けるが、
    # 中断時の再開判定を単純にするため 1 ファイルにしておく）
    tmp = cached + ".tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8") as fout:
        for src in (wiki_src, sns_src):
            with open(src, encoding="utf-8") as fin:
                for line in fin:
                    if line.strip():
                        fout.write(line)
                        n += 1
    os.replace(tmp, cached)
    print(f"wrote {cached}: {n} sentences", flush=True)
    return cached


def build_student_train_cmd(
    py: str,
    arch: str,
    out_dir: str,
    train_jsonl: str,
    teacher_pt: str,
) -> list[str]:
    """生徒 1 アーキ分のオンライン蒸留学習コマンドを組み立てる。"""
    hp = PRETRAINED_STUDENT_HP
    return [
        py, "-m", "train.train_surface_refiner",
        "--arch", arch,
        "--layer-select", LAYER_SELECT,
        "--train", train_jsonl,
        "--out", os.path.join(out_dir, f"student_{arch}.pt"),
        "--batch-sentences", str(hp["batch_sentences"]),
        "--grad-accum", str(hp["grad_accum"]),
        "--lr", hp["lr"],
        "--teacher-ckpt", teacher_pt,
        "--init-from-teacher", teacher_pt,
        "--distill-cand-kl", DISTILL_HP["cand_kl"],
        "--distill-cand-mse", DISTILL_HP["cand_mse"],
        "--distill-err-weight", DISTILL_HP["err"],
        "--distill-temp", DISTILL_HP["temp"],
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Colab GPU で Phase 2 Refiner を学習・蒸留・評価")
    ap.add_argument("--repo-root", default=os.getcwd())
    ap.add_argument(
        "--out-dir",
        default="",
        help=(
            "生成物の保存先。省略時は /content/drive/MyDrive があれば "
            "/content/drive/MyDrive/nayuta-refiner-v1、無ければ <repo-root>/logs/refiner"
        ),
    )
    ap.add_argument(
        "--student-archs",
        default=DEFAULT_STUDENT_ARCHS,
        help="蒸留する生徒アーキテクチャ（カンマ区切り。pretrained-1l / pretrained-2l）",
    )
    ap.add_argument("--wiki-train-n", type=int, default=35000, help="学習用 Wikipedia 文数")
    ap.add_argument("--sns-train-n", type=int, default=25000, help="学習用 国会会議録 文数")
    ap.add_argument("--data-limit", type=int, default=80000, help="Refiner 学習データの文数上限（0=全件）")
    ap.add_argument("--data-workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    ap.add_argument("--teacher-epochs", type=int, default=TEACHER_HP["epochs"])
    ap.add_argument("--student-epochs", type=int, default=PRETRAINED_STUDENT_HP["epochs"])
    ap.add_argument("--eval-limit", type=int, default=500, help="4 評価セットの文数上限（0=全件）")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    root = os.path.abspath(args.repo_root)
    sys.path.insert(0, root)
    py = sys.executable

    out_dir = resolve_out_dir(root, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"out_dir={out_dir}", flush=True)

    student_archs = [a.strip() for a in args.student_archs.split(",") if a.strip()]
    if not student_archs:
        raise SystemExit("--student-archs が空です")
    for arch in student_archs:
        if arch not in ("pretrained-1l", "pretrained-2l"):
            raise SystemExit(f"未対応の生徒アーキテクチャです: {arch}")
    print(f"student_archs={student_archs}", flush=True)

    # 1-2. アセット・評価セット・学習コーパス
    ensure_assets(root)
    ensure_eval_sets(root)
    exclude = ",".join(EVAL_FILES)
    corpus = ensure_train_corpus(root, out_dir, args.wiki_train_n, args.sns_train_n)

    # 3. Refiner 学習データ生成（1 段目アライメント + 局所スコア）
    data_jsonl = os.path.join(out_dir, "train_refiner.jsonl")
    if os.path.exists(data_jsonl):
        print(f"[skip] exists: {data_jsonl}", flush=True)
    else:
        run(
            [
                py, "-m", "train.build_refiner_data",
                "--input", corpus,
                "--exclude-jsonl", exclude,
                "--out", data_jsonl,
                "--limit", str(args.data_limit),
                "--hard-keep", "1.0",
                "--easy-keep", "0.5",
                "--workers", str(args.data_workers),
                "--threads", "1",
            ],
            cwd=root,
        )

    # 4. 教師 teacher-12l の学習 + 精度上限の評価
    teacher_pt = os.path.join(out_dir, "teacher_12l.pt")
    if os.path.exists(teacher_pt):
        print(f"[skip] exists: {teacher_pt}", flush=True)
    else:
        run(
            [
                py, "-m", "train.train_surface_refiner",
                "--arch", "teacher-12l",
                "--train", data_jsonl,
                "--out", teacher_pt,
                "--epochs", str(args.teacher_epochs),
                "--batch-sentences", str(TEACHER_HP["batch_sentences"]),
                "--grad-accum", str(TEACHER_HP["grad_accum"]),
                "--lr", TEACHER_HP["lr"],
                "--layer-select", LAYER_SELECT,
            ],
            cwd=root,
        )

    phase1_candidates = [
        os.path.join(root, "android/app/src/main/assets/model/surface_reranker.onnx"),
        os.path.join(DRIVE_ROOT, "nayuta-surface-v2/surface_reranker_pretrained-1l.onnx"),
    ]
    phase1_onnx = next((p for p in phase1_candidates if os.path.exists(p)), "")
    print(f"phase1_onnx={phase1_onnx or '(なし)'}", flush=True)
    teacher_eval = os.path.join(out_dir, "eval_teacher_12l.json")
    if os.path.exists(teacher_eval):
        print(f"[skip] exists: {teacher_eval}", flush=True)
    else:
        cmd = [
            py, "-m", "train.eval_surface_refiner",
            "--refiner-ckpt", teacher_pt,
            "--limit", str(args.eval_limit),
            "--threads", str(args.threads),
            "--sweep-gates",
            "--out-json", teacher_eval,
        ]
        if phase1_onnx:
            cmd += ["--phase1-onnx", phase1_onnx]
        run(cmd, cwd=root)

    # 5-6. 生徒の蒸留学習 → ONNX 書き出し（int8） → 7. 6 条件評価
    done: list[tuple[str, str, str, str]] = []
    for arch in student_archs:
        student_pt = os.path.join(out_dir, f"student_{arch}.pt")
        fp32_onnx = os.path.join(out_dir, f"refiner_{arch}_fp32.onnx")
        int8_onnx = os.path.join(out_dir, f"refiner_{arch}_int8.onnx")
        eval_json = os.path.join(out_dir, f"eval_{arch}_int8.json")

        if os.path.exists(student_pt):
            print(f"[skip] exists: {student_pt}", flush=True)
        else:
            cmd = build_student_train_cmd(py, arch, out_dir, data_jsonl, teacher_pt)
            cmd += ["--epochs", str(args.student_epochs)]
            run(cmd, cwd=root)

        if os.path.exists(int8_onnx):
            print(f"[skip] exists: {int8_onnx}", flush=True)
        else:
            run(
                [
                    py, "-m", "train.export_refiner_onnx",
                    "--checkpoint", student_pt,
                    "--fp32-out", fp32_onnx,
                    "--out", int8_onnx,
                ],
                cwd=root,
            )

        if os.path.exists(eval_json):
            print(f"[skip] exists: {eval_json}", flush=True)
        else:
            cmd = [
                py, "-m", "train.eval_surface_refiner",
                "--refiner-onnx", int8_onnx,
                "--limit", str(args.eval_limit),
                "--threads", str(args.threads),
                "--sweep-gates",
                "--out-json", eval_json,
            ]
            if os.path.exists(phase1_onnx):
                cmd += ["--phase1-onnx", phase1_onnx]
            run(cmd, cwd=root)
        done.append((arch, student_pt, int8_onnx, eval_json))

    print(f"\nALL DONE! artifacts in {out_dir}", flush=True)
    print(f"  data  : {data_jsonl}", flush=True)
    print(f"  teacher: {teacher_pt} / {teacher_eval}", flush=True)
    for arch, student_pt, int8_onnx, eval_json in done:
        print(f"  {arch}: {student_pt} / {int8_onnx} / {eval_json}", flush=True)

    # 結果サマリ（Drive 上の評価 JSON を読み直して表示する）
    print("\n=== 結果サマリ（EM / UX AUROC） ===", flush=True)
    for label, path in [("teacher-12l", teacher_eval)] + [
        (arch, ej) for arch, _s, _o, ej in done
    ]:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            results = json.load(f)
        for name, res in (results.get("datasets") or {}).items():
            conds = res.get("conditions") or {}
            em_pass1 = (conds.get("phase2_pass1") or {}).get("em", 0.0) * 100
            em_mask = (conds.get("phase2_mask") or {}).get("em", 0.0) * 100
            ux = res.get("ux") or {}
            print(
                f"  {label:16s} {name:18s} stage1={res.get('stage1_acc', 0.0)*100:5.2f}% "
                f"pass1={em_pass1:5.2f}% mask={em_mask:5.2f}% "
                f"auroc={ux.get('auroc', float('nan')):.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
